"""Tests for patchfleet.sandbox worktree isolation and pytest runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from patchfleet.models import RepoSpec
from patchfleet.sandbox import (
    TAIL_CHARS,
    IsolatedWorktree,
    cleanup_worktree,
    parse_pytest_output,
    prepare_worktree,
    run_tests,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_temp_git_repo(repo_dir: Path) -> str:
    """Create a real Git repo with an initial commit and return its HEAD SHA."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.name", "Original Author")
    _git(repo_dir, "config", "user.email", "orig@example.com")
    _git(repo_dir, "config", "commit.gpgsign", "false")
    (repo_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(repo_dir, "add", "app.py")
    _git(repo_dir, "commit", "-m", "initial commit")
    return _git(repo_dir, "rev-parse", "HEAD")


def test_prepare_and_cleanup_worktree_isolates_source_repo(tmp_path: Path) -> None:
    source_repo = tmp_path / "source_repo"
    initial_sha = _init_temp_git_repo(source_repo)
    base_dir = tmp_path / "worktrees"

    spec = RepoSpec(name="demo", path_or_url=str(source_repo), ref="HEAD")
    wt_path = prepare_worktree(spec, base_dir, "run-001")

    assert wt_path == (base_dir / "run-001").resolve()
    assert wt_path.exists()
    assert (wt_path / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    # Detached HEAD at expected commit with isolated patchfleet git config.
    assert _git(wt_path, "rev-parse", "HEAD") == initial_sha
    sym_proc = subprocess.run(
        ["git", "-C", str(wt_path), "symbolic-ref", "-q", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert sym_proc.returncode != 0  # detached HEAD

    assert _git(wt_path, "config", "user.name") == "patchfleet"
    assert _git(wt_path, "config", "user.email") == "patchfleet@local"
    assert _git(wt_path, "config", "commit.gpgsign") == "false"

    # Source repo config must remain untouched.
    assert _git(source_repo, "config", "user.name") == "Original Author"
    assert _git(source_repo, "config", "user.email") == "orig@example.com"

    # Committing in the worktree succeeds cleanly and does not affect the source repo.
    (wt_path / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(wt_path, "add", "app.py")
    _git(wt_path, "commit", "-m", "automated bisect commit")

    wt_head = _git(wt_path, "rev-parse", "HEAD")
    assert wt_head != initial_sha
    assert _git(wt_path, "log", "-1", "--format=%an <%ae>") == "patchfleet <patchfleet@local>"

    # Source repo working tree and HEAD are completely isolated.
    assert _git(source_repo, "rev-parse", "HEAD") == initial_sha
    assert (source_repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert _git(source_repo, "status", "--porcelain") == ""

    # Cleanup removes the directory and prunes the worktree from Git metadata.
    cleanup_worktree(wt_path, source_repo=source_repo)
    assert not wt_path.exists()
    wt_list = _git(source_repo, "worktree", "list", "--porcelain")
    assert str(wt_path) not in wt_list


def test_isolated_worktree_context_manager_auto_cleans_up(tmp_path: Path) -> None:
    source_repo = tmp_path / "src"
    _init_temp_git_repo(source_repo)
    base_dir = tmp_path / "wts"
    spec = RepoSpec(name="ctx-demo", path_or_url=str(source_repo), ref="HEAD")

    with IsolatedWorktree(spec, base_dir, "run-ctx") as wt_path:
        assert wt_path.exists()
        assert (wt_path / "app.py").exists()
        captured_path = wt_path

    assert not captured_path.exists()
    assert str(captured_path) not in _git(source_repo, "worktree", "list", "--porcelain")


def test_prepare_worktree_clones_remote_file_url(tmp_path: Path) -> None:
    source_repo = tmp_path / "remote_origin"
    initial_sha = _init_temp_git_repo(source_repo)
    base_dir = tmp_path / "clones"

    spec = RepoSpec(name="remote-demo", path_or_url=source_repo.as_uri(), ref="HEAD")
    wt_path = prepare_worktree(spec, base_dir, "run-clone")
    try:
        assert wt_path.exists()
        assert _git(wt_path, "rev-parse", "HEAD") == initial_sha
        assert _git(wt_path, "config", "user.name") == "patchfleet"
        assert _git(wt_path, "config", "user.email") == "patchfleet@local"
        assert _git(wt_path, "config", "commit.gpgsign") == "false"
    finally:
        cleanup_worktree(wt_path)
    assert not wt_path.exists()


def test_prepare_worktree_invalid_local_path_raises(tmp_path: Path) -> None:
    not_a_repo = tmp_path / "plain_dir"
    not_a_repo.mkdir()
    spec = RepoSpec(name="invalid", path_or_url=str(not_a_repo))
    with pytest.raises(ValueError, match="Not a valid local Git repository"):
        prepare_worktree(spec, tmp_path / "out", "run-bad")


def test_parse_pytest_output_passing() -> None:
    stdout = ".....                                                                    [100%]\n5 passed in 0.14s\n"
    res = parse_pytest_output(stdout, "", exit_code=0, duration_sec=0.14)
    assert res.passed is True
    assert res.exit_code == 0
    assert res.n_passed == 5
    assert res.n_failed == 0
    assert res.n_errors == 0
    assert res.failing_tests == []
    assert res.timed_out is False


def test_parse_pytest_output_failing_with_nodeids() -> None:
    stdout = (
        "tests/test_alpha.py::test_one FAILED                                     [ 33%]\n"
        "tests/test_alpha.py::TestGroup::test_two FAILED                          [ 66%]\n"
        "tests/test_alpha.py::test_ok PASSED                                      [100%]\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_alpha.py::test_one - AssertionError: assert 1 == 2\n"
        "FAILED tests/test_alpha.py::TestGroup::test_two - ValueError: bad input\n"
        "FAILED tests/test_beta.py::test_param[a - b] - KeyError: 'x'\n"
        "3 failed, 1 passed in 0.42s\n"
    )
    res = parse_pytest_output(stdout, "", exit_code=1, duration_sec=0.42)
    assert res.passed is False
    assert res.exit_code == 1
    assert res.n_passed == 1
    assert res.n_failed == 3
    assert res.n_errors == 0
    assert res.failing_tests == [
        "tests/test_alpha.py::test_one",
        "tests/test_alpha.py::TestGroup::test_two",
        "tests/test_beta.py::test_param[a - b]",
    ]


def test_parse_pytest_output_errors_and_tail_truncation() -> None:
    prefix = "x" * (TAIL_CHARS + 500)
    stdout = (
        f"{prefix}\n"
        "ERROR collecting tests/test_broken.py\n"
        "FAILED tests/test_ok.py::test_fail - RuntimeError: boom\n"
        "1 failed, 2 passed, 2 errors in 0.88s\n"
    )
    stderr = "e" * (TAIL_CHARS + 200)
    res = parse_pytest_output(stdout, stderr, exit_code=1, duration_sec=0.88)
    assert res.passed is False
    assert res.n_passed == 2
    assert res.n_failed == 1
    assert res.n_errors == 2
    assert res.failing_tests == ["tests/test_ok.py::test_fail"]
    assert len(res.stdout_tail) == TAIL_CHARS
    assert len(res.stderr_tail) == TAIL_CHARS
    assert res.stdout_tail.endswith("1 failed, 2 passed, 2 errors in 0.88s\n")


def test_parse_pytest_output_single_error() -> None:
    stdout = "ERROR collecting tests/test_syntax.py\n1 error in 0.05s\n"
    res = parse_pytest_output(stdout, "", exit_code=2, duration_sec=0.05)
    assert res.passed is False
    assert res.n_errors == 1
    assert res.n_passed == 0
    assert res.n_failed == 0


def test_run_tests_passing(tmp_path: Path) -> None:
    (tmp_path / "test_sample.py").write_text(
        "import os\n\n"
        "def test_add():\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_env_extra():\n"
        "    assert os.environ.get('PATCHFLEET_TEST_FLAG') == 'yes'\n",
        encoding="utf-8",
    )
    res = run_tests(tmp_path, env_extra={"PATCHFLEET_TEST_FLAG": "yes"})
    assert res.passed is True
    assert res.exit_code == 0
    assert res.n_passed == 2
    assert res.n_failed == 0
    assert res.n_errors == 0
    assert res.failing_tests == []
    assert res.timed_out is False
    assert res.duration_sec >= 0.0


def test_run_tests_failing(tmp_path: Path) -> None:
    (tmp_path / "test_fail_suite.py").write_text(
        "def test_ok():\n    assert True\n\ndef test_broken():\n    assert 2 + 2 == 5\n",
        encoding="utf-8",
    )
    res = run_tests(tmp_path)
    assert res.passed is False
    assert res.exit_code == 1
    assert res.n_passed == 1
    assert res.n_failed == 1
    assert res.timed_out is False
    assert res.failing_tests == ["test_fail_suite.py::test_broken"]


def test_run_tests_timeout(tmp_path: Path) -> None:
    (tmp_path / "test_slow.py").write_text(
        "import time\n\ndef test_hangs():\n    time.sleep(10)\n",
        encoding="utf-8",
    )
    res = run_tests(tmp_path, timeout_sec=1)
    assert res.timed_out is True
    assert res.passed is False
    assert res.exit_code == 124
    assert res.duration_sec >= 0.9
