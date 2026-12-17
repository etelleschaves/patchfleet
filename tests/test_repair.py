"""Tests for patchfleet.repair: TraceLogger, deterministic strategies, external cmd, and governor aborts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from stopcast.parsers import detect_format, load_trajectory_file

from patchfleet.models import SupervisorDecision, TestRunResult
from patchfleet.repair import RepairOutcome, TraceLogger, run_repair_loop


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(repo: Path, files: dict[str, str]) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@patchfleet.dev")
    _git(repo, "config", "user.name", "Patchfleet Test")
    for rel_path, content in files.items():
        full = repo / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial commit")
    return repo


def _run_pytest(repo: Path) -> TestRunResult:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    failing_tests = [
        line.split()[1]
        for line in proc.stdout.splitlines()
        if line.startswith("FAILED ") and len(line.split()) >= 2
    ]
    return TestRunResult(
        passed=proc.returncode == 0,
        exit_code=proc.returncode,
        duration_sec=0.1,
        n_passed=1 if proc.returncode == 0 else 0,
        n_failed=len(failing_tests) if proc.returncode != 0 else 0,
        failing_tests=failing_tests,
        stdout_tail=proc.stdout[-2000:],
        stderr_tail=proc.stderr[-2000:],
    )


def test_trace_logger_stopcast_compatibility(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.jsonl"
    logger = TraceLogger(trace_path)

    initial_fail = TestRunResult(
        passed=False,
        exit_code=1,
        duration_sec=0.5,
        n_passed=2,
        n_failed=1,
        failing_tests=["tests/test_models.py::test_forward_ref"],
        stdout_tail=(
            "FAILED tests/test_models.py::test_forward_ref - NameError: name 'Node' is not defined\n"
            "1 failed, 2 passed in 0.12s"
        ),
    )
    logger.log_test(initial_fail)
    logger.log_edit(
        "pkg/models.py",
        "Inject postponed annotations import",
        old_str="class Node:\n    pass\n",
        new_str="from __future__ import annotations\n\nclass Node:\n    pass\n",
    )
    pass_result = TestRunResult(
        passed=True,
        exit_code=0,
        duration_sec=0.4,
        n_passed=3,
        n_failed=0,
        stdout_tail="3 passed in 0.10s",
    )
    logger.log_test(pass_result)

    assert detect_format(trace_path) == "openhands"
    traj = load_trajectory_file(trace_path)
    assert traj.n_steps == 3

    step0, step1, step2 = traj.steps
    assert step0.action_kind == "test"
    assert step0.test_outcome == "fail"
    assert step0.has_error is True
    assert step0.exit_code == 1
    assert step0.error_sig == "NameError"

    assert step1.action_kind == "edit"
    assert step1.target_path == "pkg/models.py"
    assert step1.is_source_edit is True
    assert step1.edit_chars > 0
    assert step1.has_error is False
    assert step1.exit_code == 0

    assert step2.action_kind == "test"
    assert step2.test_outcome == "pass"
    assert step2.has_error is False
    assert step2.exit_code == 0

    # Appending with a new TraceLogger instance keeps unique tool_call_ids.
    logger2 = TraceLogger(trace_path)
    second_id = logger2.log_exec("git status -s", "", exit_code=0)
    assert second_id == "call_0004"
    traj2 = load_trajectory_file(trace_path)
    assert traj2.n_steps == 4


def test_strategy_a_injects_future_annotations(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_future",
        {
            "pkg/__init__.py": "",
            "pkg/graph.py": (
                '"""Graph module."""\n\n'
                'def make_child(node: "Node") -> "Node":\n'
                "    return node\n\n"
                "class Node:\n"
                "    def __init__(self, value: int) -> None:\n"
                "        self.value = value\n"
            ),
            "tests/test_graph.py": (
                "from pkg.graph import Node, make_child\n\n"
                "def test_make_child() -> None:\n"
                "    n = Node(7)\n"
                "    assert make_child(n).value == 7\n"
            ),
        },
    )

    # Simulate a codemod unquoting forward references without adding `from __future__ import annotations`.
    (repo / "pkg/graph.py").write_text(
        '"""Graph module."""\n\n'
        "def make_child(node: Node) -> Node:\n"
        "    return node\n\n"
        "class Node:\n"
        "    def __init__(self, value: int) -> None:\n"
        "        self.value = value\n",
        encoding="utf-8",
    )

    initial_test = _run_pytest(repo)
    assert not initial_test.passed
    assert "NameError" in initial_test.stdout_tail

    trace_path = tmp_path / "strategy_a.jsonl"
    outcome = run_repair_loop(
        repo,
        ["pkg/graph.py"],
        initial_test,
        _run_pytest,
        trace_path=trace_path,
    )

    assert isinstance(outcome, RepairOutcome)
    assert outcome.repaired is True
    assert outcome.aborted is False
    assert outcome.attempts == 1
    assert outcome.reverted_files == []
    assert outcome.last_test.passed is True

    repaired_src = (repo / "pkg/graph.py").read_text(encoding="utf-8")
    assert "from __future__ import annotations" in repaired_src
    assert repaired_src.index('"""Graph module."""') < repaired_src.index(
        "from __future__ import annotations"
    )

    traj = load_trajectory_file(trace_path)
    assert traj.n_steps == 3
    assert traj.steps[1].action_kind == "edit"
    assert traj.steps[2].test_outcome == "pass"


def test_strategy_a_handles_pipe_union_typeerror(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_union",
        {
            "pkg/__init__.py": "",
            "pkg/types.py": "def parse(x: int) -> int:\n    return x\n",
        },
    )
    initial_test = TestRunResult(
        passed=False,
        exit_code=1,
        duration_sec=0.1,
        n_failed=1,
        stderr_tail="pkg/types.py:1: TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'",
    )

    def mock_runner(wt: Path) -> TestRunResult:
        src = (wt / "pkg/types.py").read_text(encoding="utf-8")
        if "from __future__ import annotations" in src:
            return TestRunResult(passed=True, exit_code=0, duration_sec=0.1, n_passed=1)
        return initial_test

    outcome = run_repair_loop(
        repo,
        ["pkg/types.py"],
        initial_test,
        mock_runner,
        trace_path=tmp_path / "union_typeerror.jsonl",
    )

    assert outcome.repaired is True
    assert outcome.attempts == 1
    assert outcome.reverted_files == []
    assert "from __future__ import annotations" in (repo / "pkg/types.py").read_text(
        encoding="utf-8"
    )


def test_strategy_b_traceback_guided_revert_in_git_repo(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_revert",
        {
            "pkg/__init__.py": "",
            "pkg/good.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "pkg/bad.py": "def mul(a: int, b: int) -> int:\n    return a * b\n",
            "tests/test_math.py": (
                "from pkg.good import add\n"
                "from pkg.bad import mul\n\n"
                "def test_ops() -> None:\n"
                "    assert add(2, 3) == 5\n"
                "    assert mul(2, 3) == 6\n"
            ),
        },
    )

    # Apply a valid migration to pkg/good.py and a broken edit to pkg/bad.py.
    good_migrated = (
        "from __future__ import annotations\n\ndef add(a: int, b: int) -> int:\n    return a + b\n"
    )
    (repo / "pkg/good.py").write_text(good_migrated, encoding="utf-8")
    (repo / "pkg/bad.py").write_text(
        "def mul(a: int, b: int) -> int:\n    raise ValueError('broken migration')\n",
        encoding="utf-8",
    )

    initial_test = _run_pytest(repo)
    assert not initial_test.passed
    assert "pkg/bad.py" in initial_test.stdout_tail

    trace_path = tmp_path / "strategy_b.jsonl"
    outcome = run_repair_loop(
        repo,
        ["pkg/good.py", "pkg/bad.py"],
        initial_test,
        _run_pytest,
        trace_path=trace_path,
    )

    assert outcome.repaired is True
    assert outcome.aborted is False
    assert outcome.attempts == 1
    assert outcome.reverted_files == ["pkg/bad.py"]
    assert outcome.last_test.passed is True

    # pkg/good.py preserves the valid migration while pkg/bad.py is reverted to HEAD.
    assert (repo / "pkg/good.py").read_text(encoding="utf-8") == good_migrated
    assert "return a * b" in (repo / "pkg/bad.py").read_text(encoding="utf-8")

    traj = load_trajectory_file(trace_path)
    assert traj.n_steps == 3
    assert traj.steps[0].test_outcome == "fail"
    assert traj.steps[1].action_kind == "edit"
    assert traj.steps[1].target_path == "pkg/bad.py"
    assert traj.steps[2].test_outcome == "pass"


def test_strategy_c_fallback_revert_when_no_traceback_match(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_fallback",
        {
            "pkg/__init__.py": "",
            "pkg/first.py": "VALUE = 1\n",
            "pkg/second.py": "VALUE = 2\n",
        },
    )
    (repo / "pkg/first.py").write_text("VALUE = 10\n", encoding="utf-8")
    (repo / "pkg/second.py").write_text("VALUE = 20\n", encoding="utf-8")

    initial_test = TestRunResult(
        passed=False,
        exit_code=1,
        duration_sec=0.1,
        n_failed=1,
        stdout_tail="FAILED generic integration check\n1 failed in 0.05s",
    )

    def mock_runner(wt: Path) -> TestRunResult:
        second_ok = (wt / "pkg/second.py").read_text(encoding="utf-8").strip() == "VALUE = 2"
        if second_ok:
            return TestRunResult(
                passed=True,
                exit_code=0,
                duration_sec=0.1,
                n_passed=1,
                stdout_tail="1 passed in 0.05s",
            )
        return initial_test

    outcome = run_repair_loop(
        repo,
        ["pkg/first.py", "pkg/second.py"],
        initial_test,
        mock_runner,
        trace_path=tmp_path / "strategy_c.jsonl",
    )

    assert outcome.repaired is True
    assert outcome.attempts == 2
    assert outcome.reverted_files == ["pkg/first.py", "pkg/second.py"]


def test_external_repair_cmd_receives_context_and_fixes_repo(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_external",
        {
            "pkg/__init__.py": "",
            "pkg/calc.py": "def double(x: int) -> int:\n    return x * 2\n",
            "tests/test_calc.py": (
                "from pkg.calc import double\n\n"
                "def test_double() -> None:\n"
                "    assert double(4) == 8\n"
            ),
        },
    )
    (repo / "pkg/calc.py").write_text(
        "def double(x: int) -> int:\n    return x * 3\n",
        encoding="utf-8",
    )

    initial_test = _run_pytest(repo)
    assert not initial_test.passed

    captured_env_path = tmp_path / "captured_env.json"
    helper_script = tmp_path / "external_fix.py"
    helper_script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(captured_env_path)!r}).write_text(json.dumps({{\n"
        "    'failing_tests': os.environ.get('PATCHFLEET_FAILING_TESTS', ''),\n"
        "    'test_tail': os.environ.get('PATCHFLEET_TEST_TAIL', ''),\n"
        "}), encoding='utf-8')\n"
        "Path('pkg/calc.py').write_text('def double(x: int) -> int:\\n    return x * 2\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    trace_path = tmp_path / "external.jsonl"
    outcome = run_repair_loop(
        repo,
        ["pkg/calc.py"],
        initial_test,
        _run_pytest,
        trace_path=trace_path,
        external_repair_cmd=f'"{sys.executable}" "{helper_script}"',
    )

    assert outcome.repaired is True
    assert outcome.aborted is False
    assert outcome.attempts == 1
    assert outcome.reverted_files == []
    assert outcome.last_test.passed is True

    captured = json.loads(captured_env_path.read_text(encoding="utf-8"))
    assert "tests/test_calc.py::test_double" in captured["failing_tests"]
    assert "assert 12 == 8" in captured["test_tail"] or "AssertionError" in captured["test_tail"]

    traj = load_trajectory_file(trace_path)
    assert traj.n_steps == 3
    assert traj.steps[2].test_outcome == "pass"


def test_governor_callback_early_abort(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_abort",
        {
            "pkg/__init__.py": "",
            "pkg/mod.py": "X = 1\n",
        },
    )
    (repo / "pkg/mod.py").write_text("X = 2\n", encoding="utf-8")

    initial_test = TestRunResult(
        passed=False,
        exit_code=1,
        duration_sec=0.1,
        n_failed=1,
        failing_tests=["tests/test_mod.py::test_x"],
        stdout_tail="FAILED tests/test_mod.py::test_x\n1 failed in 0.05s",
    )

    runner_calls = 0

    def never_called_runner(_wt: Path) -> TestRunResult:
        nonlocal runner_calls
        runner_calls += 1
        return initial_test

    observed_steps: list[int] = []

    def abort_governor(trace_file: Path, attempt: int) -> SupervisorDecision:
        traj = load_trajectory_file(trace_file)
        observed_steps.append(traj.n_steps)
        return SupervisorDecision(
            step_idx=attempt,
            action="abort",
            fail_score=0.97,
            threshold=0.80,
            p_value=0.01,
            reason="Conformal risk threshold exceeded",
        )

    trace_path = tmp_path / "abort.jsonl"
    outcome = run_repair_loop(
        repo,
        ["pkg/mod.py"],
        initial_test,
        never_called_runner,
        trace_path=trace_path,
        governor_callback=abort_governor,
    )

    assert outcome.repaired is False
    assert outcome.aborted is True
    assert outcome.attempts == 0
    assert outcome.reverted_files == []
    assert runner_calls == 0
    assert observed_steps == [1]
    assert len(outcome.decisions) == 1
    assert outcome.decisions[0].action == "abort"
    # File must remain untouched when aborted before any repair edit.
    assert (repo / "pkg/mod.py").read_text(encoding="utf-8") == "X = 2\n"


def test_governor_callback_escalate_on_second_attempt(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path / "repo_escalate",
        {
            "pkg/__init__.py": "",
            "pkg/a.py": "A = 1\n",
            "pkg/b.py": "B = 1\n",
        },
    )
    (repo / "pkg/a.py").write_text("A = 2\n", encoding="utf-8")
    (repo / "pkg/b.py").write_text("B = 2\n", encoding="utf-8")

    initial_test = TestRunResult(
        passed=False,
        exit_code=1,
        duration_sec=0.1,
        n_failed=1,
        stdout_tail="FAILED pkg/a.py:1: RuntimeError: boom\n1 failed in 0.05s",
    )

    seen_step_counts: list[int] = []

    def governor(trace_file: Path, attempt: int) -> SupervisorDecision:
        traj = load_trajectory_file(trace_file)
        seen_step_counts.append(traj.n_steps)
        action = "continue" if attempt == 1 else "escalate"
        return SupervisorDecision(
            step_idx=attempt,
            action=action,
            fail_score=0.3 if attempt == 1 else 0.92,
            threshold=0.80,
            p_value=0.4 if attempt == 1 else 0.02,
            reason="escalate after failed repair attempt" if attempt == 2 else "ok",
        )

    outcome = run_repair_loop(
        repo,
        ["pkg/a.py", "pkg/b.py"],
        initial_test,
        lambda _wt: initial_test,
        trace_path=tmp_path / "escalate.jsonl",
        governor_callback=governor,
    )

    assert outcome.repaired is False
    assert outcome.aborted is True
    assert outcome.attempts == 1
    assert outcome.reverted_files == ["pkg/a.py"]
    assert seen_step_counts == [1, 3]
    assert [d.action for d in outcome.decisions] == ["continue", "escalate"]
