"""Bounded post-codemod repair loop with OpenHands-compatible JSONL trace logging."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from patchfleet.models import SupervisorDecision, TestRunResult

_FUTURE_IMPORT_LINE = "from __future__ import annotations"
_MAX_TRACE_SNIPPET_CHARS = 2000


class TraceLogger:
    """Append-only JSONL trace logger compatible with ``stopcast.parsers.load_trajectory_file``.

    Each logged action writes a pair of OpenAI / OpenHands-style records:
    1. ``{"role": "assistant", "content": ..., "tool_calls": [...]}``
    2. ``{"role": "tool", "tool_call_id": ..., "name": ..., "content": ...}``
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._call_counter = 0
        if self.path.exists():
            try:
                existing_lines = self.path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                self._call_counter = sum(1 for ln in existing_lines if '"tool_calls"' in ln)
            except OSError:
                self._call_counter = 0

    def _append(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_tool_step(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        observation: str,
        *,
        assistant_text: str = "",
    ) -> str:
        """Append one assistant tool call + tool observation pair to the JSONL trace."""
        self._call_counter += 1
        call_id = f"call_{self._call_counter:04d}"

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            ],
        }
        tool_msg: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": observation,
        }
        self._append(assistant_msg)
        self._append(tool_msg)
        return call_id

    def log_test(
        self,
        test_result: TestRunResult,
        *,
        command: str = "pytest -q",
        assistant_text: str = "Run test suite to verify migration state.",
    ) -> str:
        """Append a test execution step formatted for stopcast causal observation parsing."""
        parts: list[str] = []
        if test_result.stdout_tail.strip():
            parts.append(test_result.stdout_tail.strip())
        if test_result.stderr_tail.strip():
            parts.append(test_result.stderr_tail.strip())
        elif not parts and test_result.failing_tests:
            parts.extend(f"FAILED {t}" for t in test_result.failing_tests)

        summary_bits: list[str] = []
        if not test_result.passed:
            failed_count = test_result.n_failed
            if failed_count == 0 and test_result.n_errors == 0:
                failed_count = max(len(test_result.failing_tests), 1)
            if failed_count:
                summary_bits.append(f"{failed_count} failed")
            if test_result.n_errors:
                summary_bits.append(f"{test_result.n_errors} error")
            if test_result.n_passed:
                summary_bits.append(f"{test_result.n_passed} passed")
        else:
            passed_count = max(test_result.n_passed, 1)
            summary_bits.append(f"{passed_count} passed")

        parts.append(f"=== {', '.join(summary_bits)} ===")

        effective_exit_code = test_result.exit_code
        if not test_result.passed and effective_exit_code == 0:
            effective_exit_code = 1

        parts.append(f"[Command finished with exit code {effective_exit_code}]")
        obs = "\n".join(parts)
        return self.log_tool_step(
            "execute_bash",
            {"command": command},
            obs,
            assistant_text=assistant_text,
        )

    def log_edit(
        self,
        path: str,
        description: str,
        *,
        old_str: str = "",
        new_str: str = "",
        observation: str | None = None,
        exit_code: int = 0,
    ) -> str:
        """Append a file edit step using the OpenHands ``str_replace_editor`` schema."""
        obs = observation if observation is not None else f"Updated {path}: {description}"
        obs_with_code = f"{obs}\n[Command finished with exit code {exit_code}]"
        return self.log_tool_step(
            "str_replace_editor",
            {
                "command": "str_replace",
                "path": path,
                "old_str": old_str[:_MAX_TRACE_SNIPPET_CHARS],
                "new_str": new_str[:_MAX_TRACE_SNIPPET_CHARS],
            },
            obs_with_code,
            assistant_text=description,
        )

    def log_exec(
        self,
        command: str,
        observation: str,
        *,
        exit_code: int = 0,
        assistant_text: str = "",
    ) -> str:
        """Append a shell command execution step using ``execute_bash``."""
        text = observation.strip()
        suffix = f"[Command finished with exit code {exit_code}]"
        obs = f"{text}\n{suffix}" if text else suffix
        return self.log_tool_step(
            "execute_bash",
            {"command": command},
            obs,
            assistant_text=assistant_text or f"Execute command: {command}",
        )


@dataclass(slots=True)
class RepairOutcome:
    """Structured result of running the bounded migration repair loop."""

    repaired: bool
    attempts: int
    aborted: bool
    trace_path: Path
    reverted_files: list[str]
    last_test: TestRunResult
    decisions: list[SupervisorDecision] = field(default_factory=list)


def _normalize_modified_files(modified_files: list[str], worktree_path: Path) -> list[str]:
    """Normalize modified file paths to unique POSIX paths relative to ``worktree_path``."""
    resolved_root = worktree_path.resolve()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in modified_files:
        p = Path(raw)
        if p.is_absolute():
            try:
                rel = p.resolve().relative_to(resolved_root).as_posix()
            except ValueError:
                rel = p.as_posix()
        else:
            rel = Path(os.path.normpath(raw)).as_posix()
            if rel.startswith("./"):
                rel = rel[2:]
        if rel and rel not in seen:
            seen.add(rel)
            normalized.append(rel)
    return normalized


def _combine_test_output(test_result: TestRunResult) -> str:
    """Combine stdout and stderr tails into a single searchable string."""
    parts = [p for p in (test_result.stdout_tail, test_result.stderr_tail) if p]
    return "\n".join(parts)


def _needs_future_annotations(failure_text: str) -> bool:
    """Return True when failure output indicates missing postponed annotation evaluation."""
    return (
        "NameError" in failure_text
        or "TypeError: unsupported operand type(s) for |" in failure_text
    )


def _has_future_annotations(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            if any(alias.name == "annotations" for alias in node.names):
                return True
    return False


def _inject_future_annotations(file_path: Path) -> tuple[bool, str, str]:
    """Insert ``from __future__ import annotations`` at the legal top of a Python module.

    Returns ``(changed, old_snippet, new_snippet)``.
    """
    if not file_path.exists():
        return False, "", ""

    source = file_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False, "", ""

    if _has_future_annotations(tree):
        return False, "", ""

    lines = source.splitlines(keepends=True)
    insert_idx = 0

    if tree.body:
        first_stmt = tree.body[0]
        is_docstring = (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        )
        if is_docstring and first_stmt.end_lineno is not None:
            insert_idx = first_stmt.end_lineno
        else:
            # Place right before the first statement so shebang/encoding/header comments stay on top.
            insert_idx = max(0, first_stmt.lineno - 1)
    else:
        # Empty or comment-only file: keep any shebang/encoding lines first.
        while insert_idx < len(lines) and (
            lines[insert_idx].startswith("#") or not lines[insert_idx].strip()
        ):
            insert_idx += 1

    newline = "\r\n" if "\r\n" in source else "\n"
    insertion = f"{_FUTURE_IMPORT_LINE}{newline}"

    # Ensure previous line ends with a newline before inserting.
    if (
        insert_idx > 0
        and insert_idx <= len(lines)
        and not lines[insert_idx - 1].endswith(("\n", "\r"))
    ):
        lines[insert_idx - 1] = lines[insert_idx - 1] + newline

    if insert_idx > 0 and lines[insert_idx - 1].strip():
        insertion = newline + insertion
    if insert_idx < len(lines) and lines[insert_idx].strip():
        insertion = insertion + newline

    old_context = "".join(lines[max(0, insert_idx - 1) : min(len(lines), insert_idx + 2)])
    updated_lines = [*lines[:insert_idx], insertion, *lines[insert_idx:]]
    updated_source = "".join(updated_lines)
    file_path.write_text(updated_source, encoding="utf-8")
    new_context = "".join(
        updated_lines[max(0, insert_idx - 1) : min(len(updated_lines), insert_idx + 3)]
    )
    return True, old_context, new_context


def _rank_implicated_files(
    failure_text: str,
    candidate_files: list[str],
    failing_tests: list[str] | None = None,
) -> list[str]:
    """Rank modified files mentioned in traceback output from most-implicated to least."""
    if not candidate_files:
        return []

    search_parts = [failure_text]
    if failing_tests:
        search_parts.append("\n".join(failing_tests))
    normalized_text = "\n".join(search_parts).replace("\\", "/")
    if not normalized_text.strip():
        return []

    def _score_by(pattern_fn: Callable[[str], str]) -> list[tuple[int, int, str]]:
        scored: list[tuple[int, int, str]] = []
        for rel_path in candidate_files:
            token = pattern_fn(rel_path)
            if not token:
                continue
            regex = re.compile(rf"(?:^|[\s'\"(/\\]){re.escape(token)}(?=$|[\s'\"():,\]])")
            matches = list(regex.finditer(normalized_text))
            if matches:
                scored.append((len(matches), matches[-1].start(), rel_path))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return scored

    # First pass: exact relative path matches (avoids false positives on duplicate basenames).
    full_matches = _score_by(lambda p: p)
    if full_matches:
        return [rel_path for _, _, rel_path in full_matches]

    # Fallback: basename matches when traceback only prints filenames.
    basename_matches = _score_by(lambda p: Path(p).name)
    return [rel_path for _, _, rel_path in basename_matches]


def _git_revert_file(worktree_path: Path, rel_path: str) -> tuple[int, str, str, str]:
    """Revert a single modified file to ``HEAD`` inside ``worktree_path``."""
    target = worktree_path / rel_path
    before_text = ""
    if target.exists():
        before_text = target.read_text(encoding="utf-8", errors="replace")[
            :_MAX_TRACE_SNIPPET_CHARS
        ]

    proc = subprocess.run(
        ["git", "checkout", "HEAD", "--", rel_path],
        cwd=worktree_path,
        capture_output=True,
        text=True,
        check=False,
    )

    after_text = ""
    if target.exists():
        after_text = target.read_text(encoding="utf-8", errors="replace")[:_MAX_TRACE_SNIPPET_CHARS]

    details = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    if proc.returncode == 0:
        obs = f"Reverted {rel_path} via `git checkout HEAD -- {rel_path}`."
        if details:
            obs = f"{obs}\n{details}"
    else:
        obs = f"Failed to revert {rel_path} via `git checkout HEAD -- {rel_path}`: {details}"

    return proc.returncode, obs, before_text, after_text


def _clear_pyc_for_files(worktree_path: Path, rel_paths: list[str]) -> None:
    """Remove stale ``.pyc`` files for modified modules to avoid 1-second mtime cache hits."""
    for rel_path in rel_paths:
        target = worktree_path / rel_path
        pycache = target.parent / "__pycache__"
        if not pycache.is_dir():
            continue
        for pyc in pycache.glob(f"{target.stem}.*.pyc"):
            try:
                pyc.unlink()
            except OSError:
                pass


def _run_external_repair(
    worktree_path: Path,
    external_repair_cmd: str,
    test_result: TestRunResult,
    attempt: int,
    remaining_files: list[str],
) -> tuple[int, str]:
    """Run an external repair command with failing-test context passed via environment variables."""
    env = os.environ.copy()
    env["PATCHFLEET_FAILING_TESTS"] = "\n".join(test_result.failing_tests)
    env["PATCHFLEET_TEST_TAIL"] = _combine_test_output(test_result)
    env["PATCHFLEET_ATTEMPT"] = str(attempt)
    env["PATCHFLEET_MODIFIED_FILES"] = "\n".join(remaining_files)

    try:
        proc = subprocess.run(
            external_repair_cmd,
            shell=True,
            cwd=worktree_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        output = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        return (
            proc.returncode,
            output or f"External repair command finished with code {proc.returncode}.",
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        tail = "\n".join(part for part in (out.strip(), err.strip()) if part)
        msg = "External repair command timed out."
        return 124, f"{msg}\n{tail}".strip()


def run_repair_loop(
    worktree_path: Path,
    modified_files: list[str],
    initial_test: TestRunResult,
    test_runner: Callable[[Path], TestRunResult],
    *,
    max_attempts: int = 6,
    trace_path: Path | None = None,
    external_repair_cmd: str | None = None,
    governor_callback: Callable[[Path, int], SupervisorDecision] | None = None,
) -> RepairOutcome:
    """Attempt bounded automated repair of post-codemod test failures inside a worktree.

    Logs every step to an OpenHands-compatible JSONL trace file so ``stopcast`` can score
    the repair trajectory causally in real time.
    """
    worktree = Path(worktree_path)
    resolved_trace_path = (
        Path(trace_path)
        if trace_path is not None
        else Path(tempfile.gettempdir())
        / f"patchfleet-repair-{worktree.name}-{uuid4().hex[:8]}.jsonl"
    )
    logger = TraceLogger(resolved_trace_path)
    logger.log_test(initial_test, assistant_text="Initial post-codemod test execution.")

    reverted_files: list[str] = []
    decisions: list[SupervisorDecision] = []

    if initial_test.passed:
        return RepairOutcome(
            repaired=True,
            attempts=0,
            aborted=False,
            trace_path=resolved_trace_path,
            reverted_files=reverted_files,
            last_test=initial_test,
            decisions=decisions,
        )

    all_modified_files = _normalize_modified_files(modified_files, worktree)
    remaining_files = list(all_modified_files)
    future_annotations_applied: set[str] = set()
    current_test = initial_test
    attempts_made = 0

    for attempt in range(1, max_attempts + 1):
        if governor_callback is not None:
            decision = governor_callback(resolved_trace_path, attempt)
            decisions.append(decision)
            if decision.action in ("abort", "escalate"):
                return RepairOutcome(
                    repaired=False,
                    attempts=attempts_made,
                    aborted=True,
                    trace_path=resolved_trace_path,
                    reverted_files=reverted_files,
                    last_test=current_test,
                    decisions=decisions,
                )

        if external_repair_cmd:
            rc, cmd_out = _run_external_repair(
                worktree,
                external_repair_cmd,
                current_test,
                attempt,
                remaining_files,
            )
            logger.log_exec(
                external_repair_cmd,
                cmd_out,
                exit_code=rc,
                assistant_text=f"Repair attempt {attempt}: invoke external repair command.",
            )
        else:
            failure_text = _combine_test_output(current_test)
            implicated = _rank_implicated_files(
                failure_text,
                remaining_files,
                current_test.failing_tests,
            )
            action_taken = False

            # Strategy A: inject `from __future__ import annotations` for forward-ref / union errors.
            if _needs_future_annotations(failure_text):
                strategy_a_targets = [
                    rel
                    for rel in (implicated if implicated else remaining_files)
                    if rel not in future_annotations_applied
                ]
                injected: list[str] = []
                for rel in strategy_a_targets:
                    changed, old_snip, new_snip = _inject_future_annotations(worktree / rel)
                    future_annotations_applied.add(rel)
                    if changed:
                        injected.append(rel)
                        logger.log_edit(
                            rel,
                            f"Repair attempt {attempt} (Strategy A): inject `from __future__ import annotations` into {rel}.",
                            old_str=old_snip,
                            new_str=new_snip,
                            observation=f"Injected `from __future__ import annotations` into {rel}.",
                            exit_code=0,
                        )
                if injected:
                    action_taken = True

            # Strategy B: revert the most-implicated modified file mentioned in the traceback.
            if not action_taken and implicated:
                target = implicated[0]
                rc, obs, before_text, after_text = _git_revert_file(worktree, target)
                remaining_files.remove(target)
                reverted_files.append(target)
                logger.log_edit(
                    target,
                    f"Repair attempt {attempt} (Strategy B): revert traceback-implicated file {target}.",
                    old_str=before_text,
                    new_str=after_text,
                    observation=obs,
                    exit_code=rc,
                )
                action_taken = True

            # Strategy C: revert the next remaining modified file.
            if not action_taken and remaining_files:
                target = remaining_files.pop(0)
                rc, obs, before_text, after_text = _git_revert_file(worktree, target)
                reverted_files.append(target)
                logger.log_edit(
                    target,
                    f"Repair attempt {attempt} (Strategy C): revert next remaining modified file {target}.",
                    old_str=before_text,
                    new_str=after_text,
                    observation=obs,
                    exit_code=rc,
                )
                action_taken = True

            if not action_taken:
                # No remaining files or repair actions left to try.
                break

        attempts_made += 1
        _clear_pyc_for_files(worktree, all_modified_files)
        current_test = test_runner(worktree)
        logger.log_test(
            current_test,
            assistant_text=f"Re-run test suite after repair attempt {attempt}.",
        )
        if current_test.passed:
            return RepairOutcome(
                repaired=True,
                attempts=attempts_made,
                aborted=False,
                trace_path=resolved_trace_path,
                reverted_files=reverted_files,
                last_test=current_test,
                decisions=decisions,
            )

    return RepairOutcome(
        repaired=False,
        attempts=attempts_made,
        aborted=False,
        trace_path=resolved_trace_path,
        reverted_files=reverted_files,
        last_test=current_test,
        decisions=decisions,
    )
