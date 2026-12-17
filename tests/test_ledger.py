"""Tests for the DuckDB-backed MigrationLedger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from patchfleet.ledger import MigrationLedger
from patchfleet.models import FileEdit, MigrationRunRecord, SupervisorDecision


def _make_sample_runs() -> list[tuple[MigrationRunRecord, list[SupervisorDecision]]]:
    run_clean = MigrationRunRecord(
        run_id="run-001",
        repo_name="repo-alpha",
        pack_name="pydantic-v2",
        status="clean_pass",
        started_at="2026-01-01T10:00:00Z",
        finished_at="2026-01-01T10:00:10Z",
        duration_sec=10.0,
        files_scanned=12,
        files_changed=3,
        rules_applied=5,
        baseline_tests_ok=True,
        post_codemod_tests_ok=True,
        final_tests_ok=True,
        repair_attempts=0,
        aborted_by_stopcast=False,
        bisected_culprit=None,
        checkpoint_sha="aaa111",
        est_tokens_used=1200.0,
        est_tokens_saved=4800.0,
        diff_lines_added=20,
        diff_lines_removed=15,
        verify_ok=True,
        notes="clean migration",
        edits=[
            FileEdit(
                "src/a.py",
                "pydantic.validator_to_field_validator",
                "migrate validator",
                10,
                14,
                True,
            ),
            FileEdit("src/a.py", "pydantic.config_dict", "migrate Config", 20, 25, True),
            FileEdit(
                "src/b.py", "pydantic.validator_to_field_validator", "migrate validator", 5, 9, True
            ),
            FileEdit("src/c.py", "typing.list_builtin", "List -> list", 1, 2, False),
        ],
        unified_diff="--- a/src/a.py\n+++ b/src/a.py\n",
    )
    events_clean = [
        SupervisorDecision(
            step_idx=0,
            action="continue",
            fail_score=0.05,
            threshold=0.5,
            p_value=0.92,
            reason="healthy",
        )
    ]

    run_repaired = MigrationRunRecord(
        run_id="run-002",
        repo_name="repo-beta",
        pack_name="pydantic-v2",
        status="repaired_pass",
        started_at="2026-01-01T11:00:00Z",
        finished_at="2026-01-01T11:00:30Z",
        duration_sec=30.0,
        files_scanned=20,
        files_changed=4,
        rules_applied=6,
        baseline_tests_ok=True,
        post_codemod_tests_ok=False,
        final_tests_ok=True,
        repair_attempts=2,
        aborted_by_stopcast=False,
        bisected_culprit=None,
        checkpoint_sha="bbb222",
        est_tokens_used=3500.0,
        est_tokens_saved=6500.0,
        diff_lines_added=40,
        diff_lines_removed=30,
        verify_ok=True,
        notes="repaired in 2 attempts",
        edits=[
            FileEdit(
                "pkg/models.py",
                "pydantic.validator_to_field_validator",
                "migrate validator",
                12,
                18,
                True,
            ),
            FileEdit(
                "pkg/models.py", "pydantic.model_dump", ".dict() -> .model_dump()", 40, 41, True
            ),
        ],
        unified_diff="--- a/pkg/models.py\n+++ b/pkg/models.py\n",
    )
    events_repaired = [
        SupervisorDecision(
            step_idx=0,
            action="checkpoint",
            fail_score=0.30,
            threshold=0.5,
            p_value=0.45,
            checkpoint_sha="bbb222",
            reason="saving pre-repair checkpoint",
        ),
        SupervisorDecision(
            step_idx=1,
            action="continue",
            fail_score=0.10,
            threshold=0.5,
            p_value=0.80,
            reason="tests recovered",
        ),
    ]

    run_bisected = MigrationRunRecord(
        run_id="run-003",
        repo_name="repo-gamma",
        pack_name="pydantic-v2",
        status="partial_bisected_pass",
        started_at="2026-01-01T12:00:00Z",
        finished_at="2026-01-01T12:00:20Z",
        duration_sec=20.0,
        files_scanned=15,
        files_changed=2,
        rules_applied=3,
        baseline_tests_ok=True,
        post_codemod_tests_ok=False,
        final_tests_ok=True,
        repair_attempts=1,
        aborted_by_stopcast=False,
        bisected_culprit="src/broken.py",
        checkpoint_sha="ccc333",
        est_tokens_used=2000.0,
        est_tokens_saved=3000.0,
        diff_lines_added=10,
        diff_lines_removed=8,
        verify_ok=True,
        notes="reverted culprit",
        edits=[
            FileEdit("src/ok.py", "pydantic.config_dict", "migrate Config", 3, 7, True),
        ],
        unified_diff="",
    )

    run_aborted = MigrationRunRecord(
        run_id="run-004",
        repo_name="repo-delta",
        pack_name="pydantic-v2",
        status="aborted_by_governor",
        started_at="2026-01-01T13:00:00Z",
        finished_at="2026-01-01T13:00:40Z",
        duration_sec=40.0,
        files_scanned=10,
        files_changed=0,
        rules_applied=0,
        baseline_tests_ok=True,
        post_codemod_tests_ok=False,
        final_tests_ok=False,
        repair_attempts=3,
        aborted_by_stopcast=True,
        bisected_culprit="src/broken.py",
        checkpoint_sha="ddd444",
        est_tokens_used=2500.0,
        est_tokens_saved=7500.0,
        diff_lines_added=0,
        diff_lines_removed=0,
        verify_ok=False,
        notes="aborted by stopcast",
        edits=[],
        unified_diff="",
    )
    events_aborted = [
        SupervisorDecision(
            step_idx=0,
            action="checkpoint",
            fail_score=0.45,
            threshold=0.5,
            p_value=0.20,
            checkpoint_sha="ddd444",
            reason="checkpoint before repair",
        ),
        SupervisorDecision(
            step_idx=1,
            action="abort",
            fail_score=0.92,
            threshold=0.5,
            p_value=0.01,
            rollback_step=0,
            checkpoint_sha="ddd444",
            reason="conformal fail threshold exceeded",
        ),
    ]

    run_failed = MigrationRunRecord(
        run_id="run-005",
        repo_name="repo-epsilon",
        pack_name="typing-311",
        status="failed",
        started_at="2026-01-01T14:00:00Z",
        finished_at="2026-01-01T14:00:50Z",
        duration_sec=50.0,
        files_scanned=8,
        files_changed=1,
        rules_applied=1,
        baseline_tests_ok=True,
        post_codemod_tests_ok=False,
        final_tests_ok=False,
        repair_attempts=2,
        aborted_by_stopcast=False,
        bisected_culprit="src/other.py",
        checkpoint_sha=None,
        est_tokens_used=1800.0,
        est_tokens_saved=200.0,
        diff_lines_added=4,
        diff_lines_removed=2,
        verify_ok=False,
        notes="unrecoverable error",
        edits=[
            FileEdit("src/other.py", "pydantic.config_dict", "migrate Config", 8, 12, True),
        ],
        unified_diff="",
    )

    return [
        (run_clean, events_clean),
        (run_repaired, events_repaired),
        (run_bisected, []),
        (run_aborted, events_aborted),
        (run_failed, []),
    ]


def test_empty_ledger_metrics_and_listing(tmp_path: Path) -> None:
    db_path = tmp_path / "empty.duckdb"
    with MigrationLedger(db_path) as ledger:
        assert ledger.list_runs() == []
        metrics = ledger.summary_metrics()
        assert metrics["total_runs"] == 0
        assert metrics["passed_runs"] == 0
        assert metrics["pass_rate"] == 0.0
        assert metrics["clean_pass"] == 0
        assert metrics["repaired_pass"] == 0
        assert metrics["partial_bisected_pass"] == 0
        assert metrics["aborted_by_governor"] == 0
        assert metrics["total_files_changed"] == 0
        assert metrics["total_rules_applied"] == 0
        assert metrics["total_tokens_used"] == 0.0
        assert metrics["total_tokens_saved"] == 0.0
        assert metrics["median_duration_sec"] == 0.0
        assert metrics["top_rule_ids"] == []
        assert metrics["top_culprit_files"] == []
        assert metrics["governor_event_counts"] == {}


def test_record_query_metrics_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "ledger.duckdb"
    sample_runs = _make_sample_runs()

    with MigrationLedger(db_path) as ledger:
        for record, events in sample_runs:
            ledger.record_run(record, events=events)

    assert db_path.exists()

    # Reopen from disk to confirm full DuckDB persistence.
    with MigrationLedger(db_path) as ledger:
        runs = ledger.list_runs()
        assert len(runs) == 5
        # Ordered most recent started_at first
        assert [r["run_id"] for r in runs] == [
            "run-005",
            "run-004",
            "run-003",
            "run-002",
            "run-001",
        ]

        limited = ledger.list_runs(limit=2)
        assert [r["run_id"] for r in limited] == ["run-005", "run-004"]

        edits_run1 = ledger.list_file_edits("run-001")
        assert len(edits_run1) == 4
        assert sum(1 for e in edits_run1 if e["applied"]) == 3

        events_run4 = ledger.list_governor_events("run-004")
        assert len(events_run4) == 2
        assert events_run4[1]["action"] == "abort"
        assert events_run4[1]["rollback_step"] == 0
        assert events_run4[1]["checkpoint_sha"] == "ddd444"

        metrics = ledger.summary_metrics()
        assert metrics["total_runs"] == 5
        assert metrics["passed_runs"] == 3
        assert metrics["pass_rate"] == pytest.approx(0.6)
        assert metrics["clean_pass"] == 1
        assert metrics["repaired_pass"] == 1
        assert metrics["partial_bisected_pass"] == 1
        assert metrics["aborted_by_governor"] == 1
        assert metrics["failed"] == 1
        assert metrics["total_files_scanned"] == 65
        assert metrics["total_files_changed"] == 10
        assert metrics["total_rules_applied"] == 15
        assert metrics["total_tokens_used"] == pytest.approx(11000.0)
        assert metrics["total_tokens_saved"] == pytest.approx(22000.0)
        # Durations: [10, 20, 30, 40, 50] -> median 30.0
        assert metrics["median_duration_sec"] == pytest.approx(30.0)

        # Applied edits:
        # pydantic.validator_to_field_validator: 3 (run-001 x2, run-002 x1)
        # pydantic.config_dict: 3 (run-001 x1, run-003 x1, run-005 x1)
        # pydantic.model_dump: 1 (run-002 x1)
        # typing.list_builtin had applied=False -> excluded
        assert metrics["top_rule_ids"] == [
            {"rule_id": "pydantic.config_dict", "count": 3},
            {"rule_id": "pydantic.validator_to_field_validator", "count": 3},
            {"rule_id": "pydantic.model_dump", "count": 1},
        ]

        assert metrics["top_culprit_files"] == [
            {"culprit_file": "src/broken.py", "count": 2},
            {"culprit_file": "src/other.py", "count": 1},
        ]

        assert metrics["governor_event_counts"] == {
            "checkpoint": 2,
            "continue": 2,
            "abort": 1,
        }


def test_rerecord_run_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "upsert.duckdb"
    record, events = _make_sample_runs()[0]

    with MigrationLedger(db_path) as ledger:
        ledger.record_run(record, events=events)
        record.notes = "updated note"
        ledger.record_run(record, events=events)

        runs = ledger.list_runs()
        assert len(runs) == 1
        assert runs[0]["notes"] == "updated note"
        assert len(ledger.list_file_edits("run-001")) == 4
        assert len(ledger.list_governor_events("run-001")) == 1


def test_export_json_and_close_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "export.duckdb"
    out_path = tmp_path / "reports" / "ledger_export.json"

    ledger = MigrationLedger(db_path)
    for record, events in _make_sample_runs()[:3]:
        ledger.record_run(record, events=events)

    written = ledger.export_json(out_path)
    assert written == out_path
    assert out_path.exists()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"summary", "runs"}
    assert data["summary"]["total_runs"] == 3
    assert data["summary"]["pass_rate"] == pytest.approx(1.0)
    assert len(data["runs"]) == 3
    assert data["runs"][0]["run_id"] == "run-003"

    ledger.close()
    ledger.close()  # idempotent close
    with pytest.raises(RuntimeError, match="closed"):
        ledger.list_runs()
