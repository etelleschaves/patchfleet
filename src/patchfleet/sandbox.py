"""Isolated Git worktree management and pytest execution sandbox."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from patchfleet.models import RepoSpec, TestRunResult

TAIL_CHARS = 2500
GIT_USER_NAME = "patchfleet"
GIT_USER_EMAIL = "patchfleet@local"

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SCP_REMOTE_RE = re.compile(r"^[^/\\]+@[^/\\]+:.+")
_SUMMARY_COUNT_RE = re.compile(r"\b(\d+)\s+(passed|failed|errors?)\b")
_SUMMARY_TIME_RE = re.compile(r"\bin\s+\d+(?:\.\d+)?s\b|\bin\s+\d+m\s+\d+")
_FAILED_LINE_RE = re.compile(r"^\s*FAILED\s+(.+)$")
_VERBOSE_FAILED_RE = re.compile(r"^\s*(\S+::\S+)\s+FAILED\b")


def _is_remote_url(path_or_url: str) -> bool:
    """Return True when path_or_url looks like a Git remote URL rather than a local path."""
    return "://" in path_or_url or bool(_SCP_REMOTE_RE.match(path_or_url))


def _resolve_local_git_repo(path_or_url: str) -> Path | None:
    """Resolve a local Git repository path, or return None if remote or not a Git repo."""
    if _is_remote_url(path_or_url):
        return None
    candidate = Path(path_or_url).expanduser()
    if not candidate.exists() or not candidate.is_dir():
        return None
    proc = subprocess.run(
        ["git", "-C", str(candidate), "rev-parse", "--git-dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return candidate.resolve()


def _run_git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run a git command and raise RuntimeError with stderr on failure."""
    cmd = ["git", *args]
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Git command failed ({' '.join(cmd)}): {detail}")
    return proc


def _configure_worktree_git(
    worktree_path: Path, *, is_linked_worktree: bool, source_repo: Path | None
) -> None:
    """Configure isolated git author identity and disable GPG signing inside the worktree."""
    if is_linked_worktree and source_repo is not None:
        # Use worktree-scoped config so the source repository's user/signing config is untouched.
        ver_proc = subprocess.run(
            ["git", "-C", str(source_repo), "config", "--get", "core.repositoryformatversion"],
            capture_output=True,
            text=True,
            check=False,
        )
        current_ver = ver_proc.stdout.strip()
        if not current_ver or current_ver == "0":
            _run_git(["-C", str(source_repo), "config", "core.repositoryformatversion", "1"])
        _run_git(["-C", str(source_repo), "config", "extensions.worktreeConfig", "true"])
        scope_flag = "--worktree"
    else:
        scope_flag = "--local"

    _run_git(["-C", str(worktree_path), "config", scope_flag, "user.name", GIT_USER_NAME])
    _run_git(["-C", str(worktree_path), "config", scope_flag, "user.email", GIT_USER_EMAIL])
    _run_git(["-C", str(worktree_path), "config", scope_flag, "commit.gpgsign", "false"])


def prepare_worktree(repo_spec: RepoSpec, base_dir: Path, run_id: str) -> Path:
    """Create a clean isolated Git worktree (or clone for remote URLs) at ``base_dir / run_id``.

    Configures local git identity (``patchfleet`` / ``patchfleet@local``) and
    ``commit.gpgsign=false`` scoped to the isolated worktree so automated commits
    and git-bisect steps work without touching the source repository.
    """
    base_path = Path(base_dir).expanduser().resolve()
    base_path.mkdir(parents=True, exist_ok=True)
    worktree_path = base_path / run_id

    local_repo = _resolve_local_git_repo(repo_spec.path_or_url)
    if local_repo is not None:
        if worktree_path.exists():
            cleanup_worktree(worktree_path, source_repo=local_repo)
        _run_git(
            [
                "-C",
                str(local_repo),
                "worktree",
                "add",
                "--detach",
                str(worktree_path),
                repo_spec.ref,
            ]
        )
        _configure_worktree_git(
            worktree_path,
            is_linked_worktree=True,
            source_repo=local_repo,
        )
        return worktree_path

    if not _is_remote_url(repo_spec.path_or_url):
        raise ValueError(f"Not a valid local Git repository or remote URL: {repo_spec.path_or_url}")

    if worktree_path.exists():
        cleanup_worktree(worktree_path)

    _run_git(["clone", repo_spec.path_or_url, str(worktree_path)])
    _run_git(["-C", str(worktree_path), "checkout", "--detach", repo_spec.ref])
    _configure_worktree_git(
        worktree_path,
        is_linked_worktree=False,
        source_repo=None,
    )
    return worktree_path


def cleanup_worktree(worktree_path: Path, source_repo: Path | None = None) -> None:
    """Remove an isolated worktree or clone and prune stale Git worktree metadata."""
    wt_path = Path(worktree_path).expanduser().resolve()
    resolved_source: Path | None = (
        Path(source_repo).expanduser().resolve() if source_repo is not None else None
    )

    git_common_dir: Path | None = None
    if resolved_source is None and wt_path.exists() and (wt_path / ".git").is_file():
        proc = subprocess.run(
            ["git", "-C", str(wt_path), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw_common = Path(proc.stdout.strip())
            git_common_dir = (
                raw_common if raw_common.is_absolute() else (wt_path / raw_common).resolve()
            )

    if resolved_source is not None and resolved_source.exists():
        subprocess.run(
            ["git", "-C", str(resolved_source), "worktree", "remove", "--force", str(wt_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        subprocess.run(
            ["git", "-C", str(resolved_source), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )
    elif git_common_dir is not None and git_common_dir.exists():
        subprocess.run(
            [
                "git",
                "--git-dir",
                str(git_common_dir),
                "worktree",
                "remove",
                "--force",
                str(wt_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        subprocess.run(
            ["git", "--git-dir", str(git_common_dir), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )

    if wt_path.exists():
        shutil.rmtree(wt_path, ignore_errors=True)

    # Prune once more if fallback rmtree removed the directory.
    if resolved_source is not None and resolved_source.exists():
        subprocess.run(
            ["git", "-C", str(resolved_source), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )
    elif git_common_dir is not None and git_common_dir.exists():
        subprocess.run(
            ["git", "--git-dir", str(git_common_dir), "worktree", "prune"],
            capture_output=True,
            text=True,
            check=False,
        )


class IsolatedWorktree:
    """Context manager wrapping :func:`prepare_worktree` and :func:`cleanup_worktree`."""

    prepare_worktree = staticmethod(prepare_worktree)
    cleanup_worktree = staticmethod(cleanup_worktree)

    def __init__(
        self,
        repo_spec: RepoSpec,
        base_dir: Path,
        run_id: str,
        *,
        keep: bool = False,
    ) -> None:
        self.repo_spec = repo_spec
        self.base_dir = Path(base_dir)
        self.run_id = run_id
        self.keep = keep
        self.path: Path | None = None
        self._source_repo: Path | None = _resolve_local_git_repo(repo_spec.path_or_url)

    def __enter__(self) -> Path:
        self.path = prepare_worktree(self.repo_spec, self.base_dir, self.run_id)
        return self.path

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self.path is not None and not self.keep:
            cleanup_worktree(self.path, source_repo=self._source_repo)
            self.path = None


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def _extract_failed_nodeid(raw: str) -> str:
    """Extract the pytest nodeid from a 'FAILED <nodeid>[ - <summary>]' remainder."""
    bracket_depth = 0
    for idx, ch in enumerate(raw):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif bracket_depth == 0 and raw[idx : idx + 3] == " - ":
            return raw[:idx].strip()
    return raw.strip()


def parse_pytest_output(
    stdout: str,
    stderr: str,
    exit_code: int,
    duration_sec: float,
    timed_out: bool = False,
) -> TestRunResult:
    """Parse pytest stdout/stderr into a structured :class:`TestRunResult`."""
    clean_stdout = _strip_ansi(stdout)
    clean_stderr = _strip_ansi(stderr)
    combined_lines = f"{clean_stdout}\n{clean_stderr}".splitlines()

    # Locate the final pytest summary line (prefer one with duration, e.g. 'in 0.12s').
    summary_line = ""
    fallback_summary = ""
    for line in reversed(combined_lines):
        if _SUMMARY_COUNT_RE.search(line):
            if _SUMMARY_TIME_RE.search(line):
                summary_line = line
                break
            if not fallback_summary:
                fallback_summary = line
    target_summary = summary_line or fallback_summary

    n_passed = 0
    n_failed = 0
    n_errors = 0
    if target_summary:
        for count_str, label in _SUMMARY_COUNT_RE.findall(target_summary):
            count = int(count_str)
            if label == "passed":
                n_passed = count
            elif label == "failed":
                n_failed = count
            elif label.startswith("error"):
                n_errors = count

    failing_tests: list[str] = []
    seen: set[str] = set()
    for line in combined_lines:
        m = _FAILED_LINE_RE.match(line)
        if m:
            nodeid = _extract_failed_nodeid(m.group(1).strip())
            if "::" in nodeid and nodeid not in seen:
                seen.add(nodeid)
                failing_tests.append(nodeid)
            continue

        m_verbose = _VERBOSE_FAILED_RE.match(line)
        if m_verbose:
            nodeid = m_verbose.group(1).strip()
            if nodeid and nodeid not in seen:
                seen.add(nodeid)
                failing_tests.append(nodeid)

    passed = (not timed_out) and exit_code == 0 and n_failed == 0 and n_errors == 0

    return TestRunResult(
        passed=passed,
        exit_code=exit_code,
        duration_sec=duration_sec,
        n_passed=n_passed,
        n_failed=n_failed,
        n_errors=n_errors,
        failing_tests=failing_tests,
        stdout_tail=stdout[-TAIL_CHARS:],
        stderr_tail=stderr[-TAIL_CHARS:],
        timed_out=timed_out,
    )


def _resolve_test_cmd(test_cmd: list[str] | None) -> list[str]:
    """Resolve default pytest invocation and ensure bare 'pytest' works inside venvs."""
    if test_cmd is None:
        return [sys.executable, "-m", "pytest", "-q"]
    cmd = list(test_cmd)
    if cmd and cmd[0] == "pytest" and shutil.which("pytest") is None:
        venv_pytest = Path(sys.executable).parent / "pytest"
        if venv_pytest.exists():
            cmd[0] = str(venv_pytest)
        else:
            cmd = [sys.executable, "-m", "pytest", *cmd[1:]]
    return cmd


def run_tests(
    worktree_path: Path,
    test_cmd: list[str] | None = None,
    *,
    timeout_sec: int = 180,
    env_extra: dict[str, str] | None = None,
) -> TestRunResult:
    """Execute a test suite inside ``worktree_path`` with timeout enforcement."""
    cmd = _resolve_test_cmd(test_cmd)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=Path(worktree_path),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - start
        stdout = _coerce_text(exc.stdout)
        stderr = _coerce_text(exc.stderr)
        return parse_pytest_output(
            stdout=stdout,
            stderr=stderr,
            exit_code=124,
            duration_sec=duration,
            timed_out=True,
        )

    duration = time.monotonic() - start
    return parse_pytest_output(
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        exit_code=proc.returncode,
        duration_sec=duration,
        timed_out=False,
    )
