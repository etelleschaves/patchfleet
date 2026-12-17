"""Tests for patchfleet.governor (StopcastGovernor wrapping installed stopcast)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from stopcast.checkpoint import list_checkpoints

from patchfleet.governor import StopcastGovernor, load_stopcast_bundle


def _init_git_repo(repo_dir: Path) -> Path:
    """Create a minimal initialized Git repository with an initial commit."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(repo_dir)], check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@patchfleet.dev"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Patchfleet Test"],
        check=True,
        capture_output=True,
        text=True,
    )
    src_file = repo_dir / "app.py"
    src_file.write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo_dir), "add", "app.py"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "initial commit"],
        check=True,
        capture_output=True,
        text=True,
    )
    return repo_dir


def _write_claude_trace(path: Path, steps: list[tuple[str, dict, str, bool]]) -> Path:
    """Write a Claude Code JSONL transcript parseable by `stopcast.parsers.load_trajectory_file`.

    Each tuple is `(tool_name, tool_input, observation_text, is_error)`.
    """
    lines: list[str] = [
        json.dumps(
            {
                "sessionId": "test-session-1",
                "type": "user",
                "message": {"role": "user", "content": "Migrate repository to Pydantic v2."},
            }
        )
    ]
    for idx, (tool_name, tool_input, obs_text, is_error) in enumerate(steps):
        tu_id = f"tu_{idx}"
        lines.append(
            json.dumps(
                {
                    "sessionId": "test-session-1",
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "model": "claude-sonnet-4",
                        "usage": {"input_tokens": 500 + idx * 100, "output_tokens": 250},
                        "content": [
                            {"type": "text", "text": f"Step {idx}: running {tool_name}"},
                            {
                                "type": "tool_use",
                                "id": tu_id,
                                "name": tool_name,
                                "input": tool_input,
                            },
                        ],
                    },
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "sessionId": "test-session-1",
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tu_id,
                                "content": obs_text,
                                "is_error": is_error,
                            }
                        ],
                    },
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_bundled_stopcast_conformal_model(tmp_path: Path) -> None:
    """StopcastGovernor loads the zero-pickle default JSON conformal model out of the box."""
    gov = StopcastGovernor(alpha=0.05)

    assert gov.bundle.model_kind == "logreg-json"
    assert gov.bundle.abort_calibrator.n_cal_resolved > 0
    assert gov.bundle.positive_calibrator.n_cal > 0
    assert len(gov.bundle.abort_calibrator.cal_max_scores) > 0
    assert gov.effective_alpha == pytest.approx(0.05)

    # Custom bundle path round-trip via JSON save/load
    exported = gov.bundle.save(tmp_path / "custom_conformal.json")
    custom_gov = StopcastGovernor(bundle_path=exported, alpha=0.10)
    assert custom_gov.bundle.model_kind == "logreg-json"
    assert custom_gov.effective_alpha == pytest.approx(0.10)

    with pytest.raises(FileNotFoundError):
        load_stopcast_bundle(tmp_path / "does_not_exist.json")


def test_evaluate_healthy_trace_continue_and_checkpoint(tmp_path: Path) -> None:
    """Healthy trace returns 'continue' in progress and 'checkpoint' with real Git SHA on green tests."""
    repo = _init_git_repo(tmp_path / "repo")
    gov = StopcastGovernor(alpha=0.05)

    # 1. In-progress healthy trace (no test run yet) -> "continue"
    in_progress_trace = _write_claude_trace(
        tmp_path / "healthy_in_progress.jsonl",
        [
            ("Read", {"file_path": "app.py"}, "VALUE = 1\n", False),
            (
                "Edit",
                {"file_path": "app.py", "old_string": "VALUE = 1", "new_string": "VALUE = 2"},
                "Edited app.py successfully.",
                False,
            ),
        ],
    )
    cont_dec = gov.evaluate_trace(in_progress_trace, repo_path=repo)
    assert cont_dec.action == "continue"
    assert cont_dec.checkpoint_sha is None
    assert 0.0 <= cont_dec.p_value <= 1.0

    # 2. Healthy trace ending on green pytest -> "checkpoint" with real Git commit SHA
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    green_trace = _write_claude_trace(
        tmp_path / "healthy_green.jsonl",
        [
            ("Read", {"file_path": "app.py"}, "VALUE = 1\n", False),
            (
                "Edit",
                {"file_path": "app.py", "old_string": "VALUE = 1", "new_string": "VALUE = 2"},
                "Edited app.py successfully.",
                False,
            ),
            (
                "Bash",
                {"command": "pytest -q"},
                "=== 4 passed in 0.11s ===\nExit code: 0",
                False,
            ),
        ],
    )
    ckpt_dec = gov.evaluate_trace(green_trace, repo_path=repo)
    assert ckpt_dec.action == "checkpoint"
    assert ckpt_dec.checkpoint_sha is not None
    assert len(ckpt_dec.checkpoint_sha) == 40
    assert "tests_green" in ckpt_dec.reason

    # Verify the checkpoint SHA is a real dangling Git commit object in the repo
    cat_type = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-t", ckpt_dec.checkpoint_sha],
        check=True,
        capture_output=True,
        text=True,
    )
    assert cat_type.stdout.strip() == "commit"
    recorded = list_checkpoints(repo)
    assert len(recorded) == 1
    assert recorded[0].sha == ckpt_dec.checkpoint_sha
    assert recorded[0].reason == "tests_green"


def test_evaluate_looping_failure_trace_triggers_abort(tmp_path: Path) -> None:
    """Repeated failing commands & errors trigger selection-safe conformal abort with rollback step."""
    steps: list[tuple[str, dict, str, bool]] = [
        ("Read", {"file_path": f"mod_{i}.py"}, "VALUE = 1\n" * 60, False) for i in range(6)
    ]
    # Add a sustained failure loop repeating the same failing command and traceback
    for _ in range(55):
        steps.append(
            (
                "Bash",
                {"command": 'python -c "import app"'},
                (
                    "Traceback (most recent call last):\n"
                    "  File '<string>', line 1, in <module>\n"
                    "ModuleNotFoundError: No module named 'pydantic.v1'\n"
                    "Exit code: 1\n" + "stack frame context " * 60
                ),
                True,
            )
        )

    loop_trace = _write_claude_trace(tmp_path / "looping_failure.jsonl", steps)
    gov = StopcastGovernor(alpha=0.25)
    dec = gov.evaluate_trace(loop_trace)

    assert dec.action == "abort"
    assert dec.fail_score > dec.threshold
    assert 0.0 < dec.p_value <= 0.25
    assert dec.rollback_step is not None
    assert 0 <= dec.rollback_step < dec.step_idx
    assert dec.checkpoint_sha is None
    assert "conformal_abort" in dec.reason
    assert "consecutive command/tool errors" in dec.reason


def test_rollback_to_last_checkpoint(tmp_path: Path) -> None:
    """rollback_to_last_checkpoint returns None if empty and restores saved working tree state."""
    repo = _init_git_repo(tmp_path / "repo")
    gov = StopcastGovernor(alpha=0.05)

    # No checkpoints yet -> None
    assert gov.rollback_to_last_checkpoint(repo) is None

    # Modify file to green state and snapshot via evaluate_trace
    (repo / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
    green_trace = _write_claude_trace(
        tmp_path / "green.jsonl",
        [
            ("Bash", {"command": "pytest -q"}, "=== 2 passed in 0.05s ===\nExit code: 0", False),
        ],
    )
    dec = gov.evaluate_trace(green_trace, repo_path=repo)
    assert dec.action == "checkpoint"
    assert dec.checkpoint_sha is not None

    # Corrupt the file in the working tree
    (repo / "app.py").write_text("VALUE = 'BROKEN'\n", encoding="utf-8")
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 'BROKEN'\n"

    # Roll back to last checkpoint -> restores green state
    restored_sha = gov.rollback_to_last_checkpoint(repo)
    assert restored_sha == dec.checkpoint_sha
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 42\n"


def test_estimate_tokens_saved_and_online_aci(tmp_path: Path) -> None:
    """Verify token savings calculation and cross-repo Online ACI updates."""
    assert StopcastGovernor.estimate_tokens_saved(8, 20) == pytest.approx(14400.0)
    assert StopcastGovernor.estimate_tokens_saved(
        5, 10, avg_tokens_per_step=800.0
    ) == pytest.approx(4000.0)
    assert StopcastGovernor.estimate_tokens_saved(20, 20) == pytest.approx(0.0)
    assert StopcastGovernor.estimate_tokens_saved(25, 20) == pytest.approx(0.0)

    gov = StopcastGovernor(alpha=0.05, enable_aci=True, aci_gamma=0.05)
    assert gov.aci is not None
    initial_alpha = gov.effective_alpha

    # Feed a completed healthy trajectory into ACI
    healthy_trace = _write_claude_trace(
        tmp_path / "aci_ok.jsonl",
        [
            ("Read", {"file_path": "app.py"}, "VALUE = 1\n", False),
            ("Bash", {"command": "pytest -q"}, "=== 1 passed in 0.02s ===\nExit code: 0", False),
        ],
    )
    updated_alpha = gov.record_outcome(healthy_trace, resolved=True)
    assert updated_alpha is not None
    # Non-aborted resolved trajectory nudges alpha_t upward by gamma * target_alpha
    assert updated_alpha > initial_alpha
    assert len(gov.aci.recent_resolved_max) == 1
