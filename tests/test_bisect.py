"""Tests for atomic per-file commits and O(log F) git-bisect culprit isolation."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

from patchfleet.bisect import bisect_culprit, commit_files_atomically
from patchfleet.models import FileEdit
from patchfleet.models import TestRunResult as RunResult


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_eight_module_repo(repo: Path) -> tuple[str, list[str], dict[str, str]]:
    """Create a real Git repo with 8 Python modules and a passing pytest suite."""
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")

    pkg_dir = repo / "pkg"
    tests_dir = repo / "tests"
    pkg_dir.mkdir()
    tests_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")

    ordered_files: list[str] = []
    baseline_contents: dict[str, str] = {}

    for idx in range(1, 9):
        rel_path = f"pkg/mod_{idx}.py"
        code = (
            f'"""Module {idx} (v1 baseline)."""\n\n'
            f"from typing import List, Optional\n\n\n"
            f"def compute_{idx}(values: List[int], bias: Optional[int] = None) -> int:\n"
            f"    offset = bias if bias is not None else {idx}\n"
            f"    return sum(values) + offset\n"
        )
        (repo / rel_path).write_text(code, encoding="utf-8")
        ordered_files.append(rel_path)
        baseline_contents[rel_path] = code

    test_lines = [
        "from pkg import " + ", ".join(f"mod_{i}" for i in range(1, 9)),
        "",
        "",
        "def test_all_eight_modules() -> None:",
    ]
    for idx in range(1, 9):
        test_lines.append(f"    assert mod_{idx}.compute_{idx}([1, 2, 3]) == {6 + idx}")
        test_lines.append(f"    assert mod_{idx}.compute_{idx}([1, 2, 3], bias=0) == 6")
    (tests_dir / "test_pkg.py").write_text("\n".join(test_lines) + "\n", encoding="utf-8")

    _git(repo, "add", "-A")
    _git(repo, "commit", "--no-gpg-sign", "-m", "initial 8-module repo")
    base_sha = _git(repo, "rev-parse", "HEAD")
    return base_sha, ordered_files, baseline_contents


def _apply_eight_module_migration(
    repo: Path,
    ordered_files: list[str],
    *,
    buggy_index: int | None = 6,
) -> tuple[dict[str, list[FileEdit]], dict[str, str]]:
    """Migrate all 8 modules on disk, optionally introducing a subtle bug in one module."""
    edits_by_file: dict[str, list[FileEdit]] = {}
    migrated_contents: dict[str, str] = {}

    for idx, rel_path in enumerate(ordered_files, start=1):
        if idx == buggy_index:
            # Subtle runtime bug: `bias or idx` treats explicit `bias=0` as falsy!
            code = (
                f'"""Module {idx} (migrated v2)."""\n\n\n'
                f"def compute_{idx}(values: list[int], bias: int | None = None) -> int:\n"
                f"    offset = bias or {idx}\n"
                f"    return sum(values) + offset\n"
            )
            rule_ids = ["UP006", "BUGGY_DEFAULT_COALESCE"]
        else:
            code = (
                f'"""Module {idx} (migrated v2)."""\n\n\n'
                f"def compute_{idx}(values: list[int], bias: int | None = None) -> int:\n"
                f"    offset = bias if bias is not None else {idx}\n"
                f"    return sum(values) + offset\n"
            )
            rule_ids = ["UP006", "UP007"]

        (repo / rel_path).write_text(code, encoding="utf-8")
        migrated_contents[rel_path] = code
        edits_by_file[rel_path] = [
            FileEdit(path=rel_path, rule_id=rule_id, description=f"apply {rule_id}")
            for rule_id in rule_ids
        ]

    return edits_by_file, migrated_contents


def _run_pytest(worktree: Path) -> RunResult:
    """Execute pytest inside ``worktree`` and return a structured TestRunResult."""
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=worktree,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - start
    return RunResult(
        passed=proc.returncode == 0,
        exit_code=proc.returncode,
        duration_sec=elapsed,
        stdout_tail=proc.stdout[-500:],
        stderr_tail=proc.stderr[-500:],
    )


def test_bisect_pinpoints_module_6_and_reverts_only_culprit(tmp_path: Path) -> None:
    """8-module Git repo where ONLY module #6 breaks tests: pinpoint in <=4 runs and revert."""
    repo = tmp_path / "repo"
    base_sha, ordered_files, baseline_contents = _init_eight_module_repo(repo)
    initial_branch = _git(repo, "symbolic-ref", "--short", "HEAD")

    assert _run_pytest(repo).passed

    edits_by_file, migrated_contents = _apply_eight_module_migration(
        repo,
        ordered_files,
        buggy_index=6,
    )
    atomic_commits = commit_files_atomically(repo, edits_by_file, ordered_files)

    assert len(atomic_commits) == 8
    assert [rel for _, rel, _ in atomic_commits] == ordered_files
    for sha, rel_path, _ in atomic_commits:
        changed_in_commit = _git(repo, "show", "--name-only", "--pretty=format:", sha).splitlines()
        assert changed_in_commit == [rel_path]

    # Full migration fails before bisecting because of module #6.
    assert not _run_pytest(repo).passed

    total_test_runs = 0

    def counting_runner(wt: Path) -> RunResult:
        nonlocal total_test_runs
        total_test_runs += 1
        return _run_pytest(wt)

    max_allowed_runs = math.ceil(math.log2(len(ordered_files))) + 1  # ceil(log2 8) + 1 = 4
    result = bisect_culprit(
        repo,
        base_sha,
        atomic_commits,
        counting_runner,
        revert_culprit=True,
    )

    assert result.culprit_file == "pkg/mod_6.py"
    assert result.culprit_commit == atomic_commits[5][0]
    assert result.culprit_rule_ids == ["UP006", "BUGGY_DEFAULT_COALESCE"]
    assert result.steps_taken <= max_allowed_runs
    assert total_test_runs <= max_allowed_runs
    assert result.reverted_culprits == ["pkg/mod_6.py"]
    assert result.restored_clean is True

    # Branch tip is properly re-attached and clean.
    assert _git(repo, "symbolic-ref", "--short", "HEAD") == initial_branch
    assert _git(repo, "status", "--porcelain") == ""

    # ONLY module #6 was reverted to baseline; the other 7 migrated modules stay intact.
    assert (repo / "pkg/mod_6.py").read_text(encoding="utf-8") == baseline_contents["pkg/mod_6.py"]
    for idx in (1, 2, 3, 4, 5, 7, 8):
        rel_path = f"pkg/mod_{idx}.py"
        assert (repo / rel_path).read_text(encoding="utf-8") == migrated_contents[rel_path]

    # Final suite passes cleanly.
    assert _run_pytest(repo).passed


def test_bisect_revert_false_preserves_tip(tmp_path: Path) -> None:
    """When revert_culprit=False, bisect identifies the culprit without mutating history."""
    repo = tmp_path / "repo"
    base_sha, ordered_files, _ = _init_eight_module_repo(repo)
    edits_by_file, migrated_contents = _apply_eight_module_migration(
        repo,
        ordered_files,
        buggy_index=6,
    )
    atomic_commits = commit_files_atomically(repo, edits_by_file, ordered_files)
    tip_before = _git(repo, "rev-parse", "HEAD")

    result = bisect_culprit(
        repo,
        base_sha,
        atomic_commits,
        _run_pytest,
        revert_culprit=False,
    )

    assert result.culprit_file == "pkg/mod_6.py"
    assert result.culprit_commit == atomic_commits[5][0]
    assert result.reverted_culprits == []
    assert result.restored_clean is False
    assert _git(repo, "rev-parse", "HEAD") == tip_before
    assert (repo / "pkg/mod_6.py").read_text(encoding="utf-8") == migrated_contents["pkg/mod_6.py"]


def test_bisect_empty_and_all_passing(tmp_path: Path) -> None:
    """Empty commit list and all-passing commits return no culprit cleanly."""
    repo = tmp_path / "repo"
    base_sha, ordered_files, _ = _init_eight_module_repo(repo)

    empty_res = bisect_culprit(repo, base_sha, [], _run_pytest)
    assert empty_res.culprit_commit is None
    assert empty_res.culprit_file is None
    assert empty_res.steps_taken == 0
    assert empty_res.restored_clean is False

    edits_by_file, _ = _apply_eight_module_migration(repo, ordered_files, buggy_index=None)
    atomic_commits = commit_files_atomically(repo, edits_by_file, ordered_files)
    tip_before = _git(repo, "rev-parse", "HEAD")

    clean_res = bisect_culprit(repo, base_sha, atomic_commits, _run_pytest)
    assert clean_res.culprit_commit is None
    assert clean_res.culprit_file is None
    assert clean_res.reverted_culprits == []
    assert clean_res.restored_clean is False
    assert _git(repo, "rev-parse", "HEAD") == tip_before


def test_commit_files_atomically_resets_index_and_skips_unmodified(tmp_path: Path) -> None:
    """commit_files_atomically resets pre-staged files and skips untouched files."""
    repo = tmp_path / "repo"
    _, ordered_files, _ = _init_eight_module_repo(repo)

    # Modify only mod_2 and mod_5, and pre-stage both together before calling.
    for idx in (2, 5):
        rel = f"pkg/mod_{idx}.py"
        path = repo / rel
        path.write_text(path.read_text(encoding="utf-8") + f"# edited {idx}\n", encoding="utf-8")
    _git(repo, "add", "pkg/mod_2.py", "pkg/mod_5.py")

    edits_by_file = {
        "pkg/mod_2.py": [FileEdit(path="pkg/mod_2.py", rule_id="R2", description="r2")],
        "pkg/mod_5.py": [FileEdit(path="pkg/mod_5.py", rule_id="R5", description="r5")],
    }
    atomic_commits = commit_files_atomically(repo, edits_by_file, ordered_files)

    assert [(rel, rules) for _, rel, rules in atomic_commits] == [
        ("pkg/mod_2.py", ["R2"]),
        ("pkg/mod_5.py", ["R5"]),
    ]
    for sha, rel_path, _ in atomic_commits:
        changed = _git(repo, "show", "--name-only", "--pretty=format:", sha).splitlines()
        assert changed == [rel_path]


def test_bisect_works_in_detached_head(tmp_path: Path) -> None:
    """bisect_culprit restores and reverts properly when starting from detached HEAD."""
    repo = tmp_path / "repo"
    base_sha, ordered_files, baseline_contents = _init_eight_module_repo(repo)
    _git(repo, "checkout", "--detach", base_sha)

    edits_by_file, _ = _apply_eight_module_migration(repo, ordered_files, buggy_index=6)
    atomic_commits = commit_files_atomically(repo, edits_by_file, ordered_files)

    result = bisect_culprit(repo, base_sha, atomic_commits, _run_pytest, revert_culprit=True)
    assert result.culprit_file == "pkg/mod_6.py"
    assert result.restored_clean is True
    assert (repo / "pkg/mod_6.py").read_text(encoding="utf-8") == baseline_contents["pkg/mod_6.py"]
