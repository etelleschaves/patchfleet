"""Parallel multi-repo migration orchestrator combining AST analysis, LibCST, bisect, and stopcast."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from patchfleet.analyzer import scan_repository
from patchfleet.bisect import bisect_culprit, commit_files_atomically
from patchfleet.codemods import apply_pack_to_code
from patchfleet.governor import StopcastGovernor
from patchfleet.ledger import MigrationLedger
from patchfleet.models import (
    FileEdit,
    MigrationRunRecord,
    MigrationStatus,
    RepoSpec,
    SupervisorDecision,
)
from patchfleet.repair import TraceLogger, run_repair_loop
from patchfleet.sandbox import cleanup_worktree, prepare_worktree, run_tests
from patchfleet.verify import verify_migration


def _git_head_sha(repo_path: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _reset_worktree_hard(repo_path: Path, sha: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo_path), "reset", "--hard", sha],
        capture_output=True,
        text=True,
        check=False,
    )


def _apply_codemod_files(
    worktree_path: Path,
    ordered_files: list[str],
    pack: str,
) -> tuple[dict[str, list[FileEdit]], dict[str, str]]:
    """Apply codemod pack across ordered_files on disk; return edits_by_file and transformed contents."""
    edits_by_file: dict[str, list[FileEdit]] = {}
    transformed_by_file: dict[str, str] = {}

    for rel in ordered_files:
        fpath = worktree_path / rel
        if not fpath.is_file():
            continue
        try:
            orig = fpath.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        res = apply_pack_to_code(orig, rel, pack=pack)
        if res.changed and res.error is None:
            fpath.write_text(res.transformed_code, encoding="utf-8")
            edits_by_file[rel] = list(res.edits)
            transformed_by_file[rel] = res.transformed_code

    return edits_by_file, transformed_by_file


def migrate_repository(
    repo_spec: RepoSpec,
    *,
    pack: str = "all",
    worktrees_dir: Path | None = None,
    ledger: MigrationLedger | None = None,
    ledger_lock: threading.Lock | None = None,
    governor: StopcastGovernor | None = None,
    max_repair_attempts: int = 5,
    external_repair_cmd: str | None = None,
    run_bisect: bool = True,
    keep_worktree: bool = False,
    skip_baseline_tests: bool = False,
) -> MigrationRunRecord:
    """Execute the full isolated migration pipeline for a single repository."""
    run_id = f"{repo_spec.name}-{uuid.uuid4().hex[:8]}"
    started_at = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()

    gov = governor or StopcastGovernor(alpha=0.05)
    base_dir = worktrees_dir or Path(tempfile.mkdtemp(prefix="patchfleet-wt-"))
    base_dir.mkdir(parents=True, exist_ok=True)
    source_repo = Path(repo_spec.path_or_url) if Path(repo_spec.path_or_url).exists() else None
    wt_path: Path | None = None
    decisions: list[SupervisorDecision] = []

    try:
        wt_path = prepare_worktree(repo_spec, base_dir, run_id)
        base_sha = _git_head_sha(wt_path)
        trace_path = base_dir / f"{run_id}.trace.jsonl"
        tracer = TraceLogger(trace_path)

        def _run_suite(p: Path):
            py_paths = [str(p)]
            if (p / "src").is_dir():
                py_paths.insert(0, str(p / "src"))
            return run_tests(
                p,
                test_cmd=repo_spec.test_cmd,
                timeout_sec=repo_spec.timeout_sec,
                env_extra={"PYTHONPATH": ":".join(py_paths)},
            )

        # 1. Baseline tests
        if skip_baseline_tests:
            baseline_ok = True
        else:
            base_test = _run_suite(wt_path)
            baseline_ok = base_test.passed
            if not baseline_ok:
                rec = MigrationRunRecord(
                    run_id=run_id,
                    repo_name=repo_spec.name,
                    pack_name=pack,
                    status="baseline_failed",
                    started_at=started_at,
                    finished_at=datetime.now(UTC).isoformat(),
                    duration_sec=round(time.perf_counter() - t0, 3),
                    baseline_tests_ok=False,
                    notes=f"Baseline tests failed (exit={base_test.exit_code}, failed={base_test.n_failed})",
                )
                _persist(ledger, ledger_lock, rec, decisions)
                return rec

        # 2. Static AST dependency graph & leaf-first topological ordering
        scan = scan_repository(wt_path)
        edits_by_file, transformed_by_file = _apply_codemod_files(
            wt_path, scan.topological_order, pack=pack
        )
        all_edits = [e for edits in edits_by_file.values() for e in edits]
        modified_files = [f for f in scan.topological_order if f in edits_by_file]

        if not modified_files:
            rec = MigrationRunRecord(
                run_id=run_id,
                repo_name=repo_spec.name,
                pack_name=pack,
                status="no_changes",
                started_at=started_at,
                finished_at=datetime.now(UTC).isoformat(),
                duration_sec=round(time.perf_counter() - t0, 3),
                files_scanned=len(scan.python_files),
                baseline_tests_ok=baseline_ok,
                post_codemod_tests_ok=baseline_ok,
                final_tests_ok=baseline_ok,
                notes="No matching migration rules found.",
            )
            _persist(ledger, ledger_lock, rec, decisions)
            return rec

        # Log codemod edits to stopcast trace
        for rel in modified_files:
            tracer.log_edit(rel, f"Applied {len(edits_by_file[rel])} rules from pack={pack}")

        # 3. Post-codemod test run
        post_test = _run_suite(wt_path)
        tracer.log_test(post_test, command=" ".join(repo_spec.test_cmd))

        status: MigrationStatus
        final_ok = post_test.passed
        repair_attempts = 0
        aborted_by_stopcast = False
        bisected_culprit: str | None = None
        checkpoint_sha: str | None = None
        est_tokens_saved = 0.0
        notes = ""

        if post_test.passed:
            dec = gov.evaluate_trace(trace_path, repo_path=wt_path, step_idx=len(modified_files))
            decisions.append(dec)
            checkpoint_sha = dec.checkpoint_sha
            status = "clean_pass"
            notes = f"Clean pass on first test run ({post_test.n_passed} passed)."
        else:
            # 4. Bounded repair loop governed by stopcast conformal supervisor
            def _gov_cb(tp: Path, attempt: int) -> SupervisorDecision:
                d = gov.evaluate_trace(
                    tp, repo_path=wt_path, step_idx=len(modified_files) + attempt
                )
                decisions.append(d)
                return d

            repair_out = run_repair_loop(
                wt_path,
                modified_files,
                post_test,
                _run_suite,
                max_attempts=max_repair_attempts,
                trace_path=trace_path,
                external_repair_cmd=external_repair_cmd,
                governor_callback=_gov_cb,
            )
            repair_attempts = repair_out.attempts
            aborted_by_stopcast = repair_out.aborted

            if repair_out.repaired:
                final_ok = True
                status = "repaired_pass"
                notes = f"Repaired in {repair_attempts} attempt(s); reverted={repair_out.reverted_files}."
                dec = gov.evaluate_trace(
                    trace_path, repo_path=wt_path, step_idx=len(modified_files) + repair_attempts
                )
                decisions.append(dec)
                checkpoint_sha = dec.checkpoint_sha
            elif aborted_by_stopcast:
                est_tokens_saved = gov.estimate_tokens_saved(
                    aborted_at_step=repair_attempts, max_steps=max_repair_attempts
                )
                status = "aborted_by_governor"
                notes = "Repair loop aborted early by stopcast conformal governor."
            else:
                status = "failed"
                notes = f"Repair loop exhausted ({repair_attempts} attempts)."

            # 5. If still failing and run_bisect=True, isolate culprit via O(log F) git bisect
            if not final_ok and run_bisect and len(modified_files) >= 1:
                _reset_worktree_hard(wt_path, base_sha)
                for rel, content in transformed_by_file.items():
                    (wt_path / rel).write_text(content, encoding="utf-8")

                atomic = commit_files_atomically(wt_path, edits_by_file, modified_files)
                bres = bisect_culprit(wt_path, base_sha, atomic, _run_suite, revert_culprit=True)
                bisected_culprit = bres.culprit_file
                if bres.restored_clean:
                    final_ok = True
                    status = "partial_bisected_pass"
                    notes = (
                        f"Bisected culprit '{bres.culprit_file}' in {bres.steps_taken} step(s); "
                        f"reverted culprit and preserved {len(modified_files) - 1} clean files."
                    )

        # 6. Final quality & security verification
        verify = verify_migration(wt_path, modified_files, base_ref=base_sha)
        est_tokens_used = float(trace_path.stat().st_size) / 4.0 if trace_path.exists() else 0.0

        rec = MigrationRunRecord(
            run_id=run_id,
            repo_name=repo_spec.name,
            pack_name=pack,
            status=status,
            started_at=started_at,
            finished_at=datetime.now(UTC).isoformat(),
            duration_sec=round(time.perf_counter() - t0, 3),
            files_scanned=len(scan.python_files),
            files_changed=len(modified_files),
            rules_applied=len(all_edits),
            baseline_tests_ok=baseline_ok,
            post_codemod_tests_ok=post_test.passed,
            final_tests_ok=final_ok,
            repair_attempts=repair_attempts,
            aborted_by_stopcast=aborted_by_stopcast,
            bisected_culprit=bisected_culprit,
            checkpoint_sha=checkpoint_sha,
            est_tokens_used=round(est_tokens_used, 1),
            est_tokens_saved=round(est_tokens_saved, 1),
            diff_lines_added=verify.diff_lines_added,
            diff_lines_removed=verify.diff_lines_removed,
            verify_ok=verify.ok,
            notes=notes,
            edits=all_edits,
            unified_diff=verify.unified_diff,
        )
        _persist(ledger, ledger_lock, rec, decisions)
        return rec
    finally:
        if wt_path is not None and not keep_worktree:
            cleanup_worktree(wt_path, source_repo=source_repo)


def _persist(
    ledger: MigrationLedger | None,
    lock: threading.Lock | None,
    record: MigrationRunRecord,
    decisions: list[SupervisorDecision],
) -> None:
    if ledger is None:
        return
    if lock is not None:
        with lock:
            ledger.record_run(record, events=decisions)
    else:
        ledger.record_run(record, events=decisions)


def migrate_batch(
    repo_specs: list[RepoSpec],
    *,
    pack: str = "all",
    worktrees_dir: Path | None = None,
    ledger: MigrationLedger | None = None,
    alpha: float = 0.05,
    max_workers: int = 4,
    max_repair_attempts: int = 5,
    external_repair_cmd: str | None = None,
    run_bisect: bool = True,
    skip_baseline_tests: bool = False,
) -> list[MigrationRunRecord]:
    """Run migrations concurrently across a fleet of repositories."""
    lock = threading.Lock()
    results: list[MigrationRunRecord] = []

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(repo_specs) or 1))) as pool:
        futs = {
            pool.submit(
                migrate_repository,
                spec,
                pack=pack,
                worktrees_dir=worktrees_dir,
                ledger=ledger,
                ledger_lock=lock,
                governor=StopcastGovernor(alpha=alpha),
                max_repair_attempts=max_repair_attempts,
                external_repair_cmd=external_repair_cmd,
                run_bisect=run_bisect,
                skip_baseline_tests=skip_baseline_tests,
            ): spec
            for spec in repo_specs
        }
        for fut in as_completed(futs):
            results.append(fut.result())

    order = {s.name: i for i, s in enumerate(repo_specs)}
    results.sort(key=lambda r: order.get(r.repo_name, 0))
    return results
