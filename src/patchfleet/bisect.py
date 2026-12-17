"""Per-file atomic commit staging and O(log F) git-bisect culprit isolation."""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Callable
from pathlib import Path

from patchfleet.models import BisectResult, FileEdit, TestRunResult


def _git(
    worktree_path: Path,
    *args: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a git command inside ``worktree_path``."""
    proc = subprocess.run(
        ["git", *args],
        cwd=worktree_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed (rc={proc.returncode}): {detail}")
    return proc


def _git_commit_prefix(worktree_path: Path) -> list[str]:
    """Return fallback author/committer ``-c`` flags only if git identity is unset."""
    prefix: list[str] = []
    if _git(worktree_path, "config", "user.name", check=False).returncode != 0:
        prefix.extend(["-c", "user.name=patchfleet"])
    if _git(worktree_path, "config", "user.email", check=False).returncode != 0:
        prefix.extend(["-c", "user.email=patchfleet@local"])
    return prefix


def _normalize_rel_path(worktree_path: Path, raw_path: str) -> str:
    """Normalize a file path to a worktree-relative POSIX path."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve().relative_to(worktree_path.resolve()).as_posix()
    return candidate.as_posix()


def _extract_rule_ids(
    edits_by_file: dict[str, list[FileEdit]],
    raw_key: str,
    rel_path: str,
    worktree_path: Path,
) -> list[str]:
    """Collect deduplicated applied rule IDs for a file in order."""
    edits = edits_by_file.get(raw_key)
    if edits is None:
        edits = edits_by_file.get(rel_path)
    if edits is None:
        for key, value in edits_by_file.items():
            if _normalize_rel_path(worktree_path, key) == rel_path:
                edits = value
                break
    if not edits:
        return []
    return list(dict.fromkeys(edit.rule_id for edit in edits if edit.applied))


def _invalidate_pyc(worktree_path: Path, rel_paths: list[str]) -> None:
    """Remove cached ``.pyc`` files for given Python modules to avoid stale bytecode."""
    for rel_path in rel_paths:
        file_path = worktree_path / rel_path
        pycache_dir = file_path.parent / "__pycache__"
        if not pycache_dir.is_dir():
            continue
        for pyc_file in pycache_dir.glob(f"{file_path.stem}.*.pyc"):
            try:
                pyc_file.unlink()
            except OSError:
                pass
    importlib.invalidate_caches()


def _restore_ref(
    worktree_path: Path,
    original_branch: str | None,
    original_head: str,
) -> None:
    """Restore the worktree HEAD to its original branch or detached commit."""
    if original_branch:
        _git(worktree_path, "checkout", "--quiet", original_branch)
    else:
        _git(worktree_path, "checkout", "--detach", "--quiet", original_head)


def _revert_single_culprit(
    worktree_path: Path,
    base_sha: str,
    culprit_sha: str,
    culprit_file: str,
) -> None:
    """Revert only the culprit file on top of the current branch tip."""
    commit_prefix = _git_commit_prefix(worktree_path)
    revert_proc = _git(
        worktree_path,
        *commit_prefix,
        "revert",
        "--no-edit",
        "--no-gpg-sign",
        culprit_sha,
        check=False,
    )
    if revert_proc.returncode == 0:
        return

    # Fall back to restoring the culprit file directly from base_sha.
    _git(worktree_path, "revert", "--abort", check=False)
    existed_in_base = (
        _git(
            worktree_path,
            "cat-file",
            "-e",
            f"{base_sha}:{culprit_file}",
            check=False,
        ).returncode
        == 0
    )
    if existed_in_base:
        _git(worktree_path, "checkout", base_sha, "--", culprit_file)
    else:
        _git(worktree_path, "rm", "-f", "--", culprit_file)

    diff_proc = _git(
        worktree_path,
        "diff",
        "--cached",
        "--quiet",
        "--",
        culprit_file,
        check=False,
    )
    if diff_proc.returncode != 0:
        _git(
            worktree_path,
            *commit_prefix,
            "commit",
            "--no-gpg-sign",
            "-m",
            f"patchfleet: revert culprit {culprit_file} ({culprit_sha[:8]})",
        )


def commit_files_atomically(
    worktree_path: Path,
    edits_by_file: dict[str, list[FileEdit]],
    ordered_files: list[str],
) -> list[tuple[str, str, list[str]]]:
    """Commit each modified file in ``ordered_files`` as its own atomic Git commit.

    Resets the staging index first, then stages and commits each modified file one
    by one with ``--no-gpg-sign``, returning ``[(commit_sha, rel_path, rule_ids), ...]``.
    """
    worktree_path = Path(worktree_path)
    _git(worktree_path, "reset", "--quiet")

    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_path in ordered_files:
        rel_path = _normalize_rel_path(worktree_path, raw_path)
        if rel_path not in seen:
            seen.add(rel_path)
            candidates.append((raw_path, rel_path))

    for raw_path in sorted(edits_by_file):
        rel_path = _normalize_rel_path(worktree_path, raw_path)
        if rel_path not in seen:
            seen.add(rel_path)
            candidates.append((raw_path, rel_path))

    commit_prefix = _git_commit_prefix(worktree_path)
    atomic_commits: list[tuple[str, str, list[str]]] = []

    for raw_key, rel_path in candidates:
        status_out = _git(
            worktree_path,
            "status",
            "--porcelain",
            "--",
            rel_path,
        ).stdout.strip()
        if not status_out:
            continue

        _git(worktree_path, "add", "-A", "--", rel_path)
        diff_proc = _git(
            worktree_path,
            "diff",
            "--cached",
            "--quiet",
            "--",
            rel_path,
            check=False,
        )
        if diff_proc.returncode == 0:
            continue

        rule_ids = _extract_rule_ids(edits_by_file, raw_key, rel_path, worktree_path)
        rules_suffix = f" [{', '.join(rule_ids)}]" if rule_ids else ""
        message = f"patchfleet: migrate {rel_path}{rules_suffix}"
        _git(worktree_path, *commit_prefix, "commit", "--no-gpg-sign", "-m", message)
        commit_sha = _git(worktree_path, "rev-parse", "HEAD").stdout.strip()
        atomic_commits.append((commit_sha, rel_path, rule_ids))

    return atomic_commits


def bisect_culprit(
    worktree_path: Path,
    base_sha: str,
    atomic_commits: list[tuple[str, str, list[str]]],
    test_runner: Callable[[Path], TestRunResult],
    *,
    revert_culprit: bool = True,
) -> BisectResult:
    """Binary-search per-file atomic commits in O(log F) to isolate the first failing commit.

    Checks out detached commits at ``mid = (lo + hi) // 2`` and invokes ``test_runner``
    to find the earliest commit that breaks the test suite. Restores the original branch
    tip afterward, and when ``revert_culprit=True`` reverts only the isolated culprit file
    and re-runs ``test_runner`` to confirm ``restored_clean=True``.
    """
    worktree_path = Path(worktree_path)
    if not atomic_commits:
        return BisectResult(
            culprit_commit=None,
            culprit_file=None,
            culprit_rule_ids=[],
            steps_taken=0,
            reverted_culprits=[],
            restored_clean=False,
        )

    branch_proc = _git(
        worktree_path,
        "symbolic-ref",
        "--quiet",
        "--short",
        "HEAD",
        check=False,
    )
    original_branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None
    original_head = _git(worktree_path, "rev-parse", "HEAD").stdout.strip()
    tracked_files = [rel_path for _, rel_path, _ in atomic_commits]

    lo = 0
    hi = len(atomic_commits) - 1
    culprit_idx: int | None = None
    steps_taken = 0

    try:
        while lo <= hi:
            mid = (lo + hi) // 2
            mid_sha = atomic_commits[mid][0]
            _git(worktree_path, "checkout", "--detach", "--quiet", mid_sha)
            _invalidate_pyc(worktree_path, tracked_files)
            run_result = test_runner(worktree_path)
            steps_taken += 1
            if run_result.passed:
                lo = mid + 1
            else:
                culprit_idx = mid
                hi = mid - 1
    finally:
        _restore_ref(worktree_path, original_branch, original_head)
        _invalidate_pyc(worktree_path, tracked_files)

    if culprit_idx is None:
        return BisectResult(
            culprit_commit=None,
            culprit_file=None,
            culprit_rule_ids=[],
            steps_taken=steps_taken,
            reverted_culprits=[],
            restored_clean=False,
        )

    culprit_sha, culprit_file, culprit_rule_ids = atomic_commits[culprit_idx]
    reverted_culprits: list[str] = []
    restored_clean = False

    if revert_culprit:
        _revert_single_culprit(worktree_path, base_sha, culprit_sha, culprit_file)
        _invalidate_pyc(worktree_path, [culprit_file])
        reverted_culprits.append(culprit_file)
        verify_result = test_runner(worktree_path)
        restored_clean = verify_result.passed

    return BisectResult(
        culprit_commit=culprit_sha,
        culprit_file=culprit_file,
        culprit_rule_ids=list(culprit_rule_ids),
        steps_taken=steps_taken,
        reverted_culprits=reverted_culprits,
        restored_clean=restored_clean,
    )
