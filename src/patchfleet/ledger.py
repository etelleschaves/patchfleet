"""DuckDB-backed telemetry and ROI ledger for patchfleet migration runs."""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType
from typing import Any

import duckdb

from patchfleet.models import MigrationRunRecord, SupervisorDecision

_RUN_COLUMNS: tuple[str, ...] = (
    "run_id",
    "repo_name",
    "pack_name",
    "status",
    "started_at",
    "finished_at",
    "duration_sec",
    "files_scanned",
    "files_changed",
    "rules_applied",
    "baseline_tests_ok",
    "post_codemod_tests_ok",
    "final_tests_ok",
    "repair_attempts",
    "aborted_by_stopcast",
    "bisected_culprit",
    "checkpoint_sha",
    "est_tokens_used",
    "est_tokens_saved",
    "diff_lines_added",
    "diff_lines_removed",
    "verify_ok",
    "notes",
    "unified_diff",
)

_EDIT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "repo_name",
    "path",
    "rule_id",
    "description",
    "line_start",
    "line_end",
    "applied",
)

_EVENT_COLUMNS: tuple[str, ...] = (
    "run_id",
    "step_idx",
    "action",
    "fail_score",
    "threshold",
    "p_value",
    "rollback_step",
    "checkpoint_sha",
    "reason",
)


class MigrationLedger:
    """Normalized DuckDB ledger recording migration runs, file edits, and governor events."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = db_path
        db_str = str(db_path)
        if db_str != ":memory:":
            Path(db_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn: duckdb.DuckDBPyConnection | None = duckdb.connect(db_str)
        self._init_schema()

    def _require_conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            raise RuntimeError("MigrationLedger connection is closed")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._require_conn()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS migration_runs (
                run_id VARCHAR PRIMARY KEY,
                repo_name VARCHAR NOT NULL,
                pack_name VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                started_at VARCHAR NOT NULL,
                finished_at VARCHAR NOT NULL,
                duration_sec DOUBLE NOT NULL,
                files_scanned INTEGER NOT NULL,
                files_changed INTEGER NOT NULL,
                rules_applied INTEGER NOT NULL,
                baseline_tests_ok BOOLEAN NOT NULL,
                post_codemod_tests_ok BOOLEAN NOT NULL,
                final_tests_ok BOOLEAN NOT NULL,
                repair_attempts INTEGER NOT NULL,
                aborted_by_stopcast BOOLEAN NOT NULL,
                bisected_culprit VARCHAR,
                checkpoint_sha VARCHAR,
                est_tokens_used DOUBLE NOT NULL,
                est_tokens_saved DOUBLE NOT NULL,
                diff_lines_added INTEGER NOT NULL,
                diff_lines_removed INTEGER NOT NULL,
                verify_ok BOOLEAN NOT NULL,
                notes VARCHAR NOT NULL,
                unified_diff VARCHAR NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS file_edits (
                run_id VARCHAR NOT NULL,
                repo_name VARCHAR NOT NULL,
                path VARCHAR NOT NULL,
                rule_id VARCHAR NOT NULL,
                description VARCHAR NOT NULL,
                line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL,
                applied BOOLEAN NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS governor_events (
                run_id VARCHAR NOT NULL,
                step_idx INTEGER NOT NULL,
                action VARCHAR NOT NULL,
                fail_score DOUBLE NOT NULL,
                threshold DOUBLE NOT NULL,
                p_value DOUBLE NOT NULL,
                rollback_step INTEGER,
                checkpoint_sha VARCHAR,
                reason VARCHAR NOT NULL
            )
            """
        )

    def record_run(
        self,
        record: MigrationRunRecord,
        events: list[SupervisorDecision] | None = None,
    ) -> None:
        """Persist a migration run record along with its file edits and governor events."""
        conn = self._require_conn()
        run_placeholders = ", ".join(["?"] * len(_RUN_COLUMNS))
        run_cols_sql = ", ".join(_RUN_COLUMNS)
        run_values = [getattr(record, col) for col in _RUN_COLUMNS]

        edit_rows = [
            (
                record.run_id,
                record.repo_name,
                edit.path,
                edit.rule_id,
                edit.description,
                edit.line_start,
                edit.line_end,
                edit.applied,
            )
            for edit in record.edits
        ]
        event_rows = [
            (
                record.run_id,
                event.step_idx,
                event.action,
                event.fail_score,
                event.threshold,
                event.p_value,
                event.rollback_step,
                event.checkpoint_sha,
                event.reason,
            )
            for event in (events or [])
        ]

        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute("DELETE FROM file_edits WHERE run_id = ?", [record.run_id])
            conn.execute("DELETE FROM governor_events WHERE run_id = ?", [record.run_id])
            conn.execute("DELETE FROM migration_runs WHERE run_id = ?", [record.run_id])
            conn.execute(
                f"INSERT INTO migration_runs ({run_cols_sql}) VALUES ({run_placeholders})",
                run_values,
            )
            if edit_rows:
                edit_cols_sql = ", ".join(_EDIT_COLUMNS)
                edit_placeholders = ", ".join(["?"] * len(_EDIT_COLUMNS))
                conn.executemany(
                    f"INSERT INTO file_edits ({edit_cols_sql}) VALUES ({edit_placeholders})",
                    edit_rows,
                )
            if event_rows:
                event_cols_sql = ", ".join(_EVENT_COLUMNS)
                event_placeholders = ", ".join(["?"] * len(_EVENT_COLUMNS))
                conn.executemany(
                    f"INSERT INTO governor_events ({event_cols_sql}) VALUES ({event_placeholders})",
                    event_rows,
                )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def list_runs(self, limit: int | None = 100) -> list[dict[str, Any]]:
        """Return persisted migration runs ordered from most recent to oldest."""
        conn = self._require_conn()
        cols_sql = ", ".join(_RUN_COLUMNS)
        if limit is None:
            cursor = conn.execute(
                f"SELECT {cols_sql} FROM migration_runs ORDER BY started_at DESC, run_id DESC"
            )
        else:
            cursor = conn.execute(
                f"SELECT {cols_sql} FROM migration_runs ORDER BY started_at DESC, run_id DESC LIMIT ?",
                [limit],
            )
        rows = cursor.fetchall()
        return [dict(zip(_RUN_COLUMNS, row, strict=True)) for row in rows]

    def list_file_edits(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return persisted file edits, optionally filtered by run_id."""
        conn = self._require_conn()
        cols_sql = ", ".join(_EDIT_COLUMNS)
        if run_id is None:
            rows = conn.execute(f"SELECT {cols_sql} FROM file_edits").fetchall()
        else:
            rows = conn.execute(
                f"SELECT {cols_sql} FROM file_edits WHERE run_id = ?",
                [run_id],
            ).fetchall()
        return [dict(zip(_EDIT_COLUMNS, row, strict=True)) for row in rows]

    def list_governor_events(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Return persisted stopcast governor events, optionally filtered by run_id."""
        conn = self._require_conn()
        cols_sql = ", ".join(_EVENT_COLUMNS)
        if run_id is None:
            rows = conn.execute(
                f"SELECT {cols_sql} FROM governor_events ORDER BY run_id, step_idx"
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT {cols_sql} FROM governor_events WHERE run_id = ? ORDER BY step_idx",
                [run_id],
            ).fetchall()
        return [dict(zip(_EVENT_COLUMNS, row, strict=True)) for row in rows]

    def summary_metrics(self) -> dict[str, Any]:
        """Compute aggregate migration telemetry and ROI metrics via SQL."""
        conn = self._require_conn()
        agg_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_runs,
                COALESCE(SUM(CASE WHEN status IN ('clean_pass', 'repaired_pass', 'partial_bisected_pass') THEN 1 ELSE 0 END), 0) AS passed_runs,
                COALESCE(SUM(CASE WHEN status = 'clean_pass' THEN 1 ELSE 0 END), 0) AS clean_pass,
                COALESCE(SUM(CASE WHEN status = 'repaired_pass' THEN 1 ELSE 0 END), 0) AS repaired_pass,
                COALESCE(SUM(CASE WHEN status = 'partial_bisected_pass' THEN 1 ELSE 0 END), 0) AS partial_bisected_pass,
                COALESCE(SUM(CASE WHEN status = 'aborted_by_governor' THEN 1 ELSE 0 END), 0) AS aborted_by_governor,
                COALESCE(SUM(CASE WHEN status = 'baseline_failed' THEN 1 ELSE 0 END), 0) AS baseline_failed,
                COALESCE(SUM(CASE WHEN status = 'no_changes' THEN 1 ELSE 0 END), 0) AS no_changes,
                COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) AS failed,
                COALESCE(SUM(files_scanned), 0) AS total_files_scanned,
                COALESCE(SUM(files_changed), 0) AS total_files_changed,
                COALESCE(SUM(rules_applied), 0) AS total_rules_applied,
                COALESCE(SUM(est_tokens_used), 0.0) AS total_tokens_used,
                COALESCE(SUM(est_tokens_saved), 0.0) AS total_tokens_saved,
                COALESCE(SUM(diff_lines_added), 0) AS total_diff_lines_added,
                COALESCE(SUM(diff_lines_removed), 0) AS total_diff_lines_removed,
                COALESCE(MEDIAN(duration_sec), 0.0) AS median_duration_sec
            FROM migration_runs
            """
        ).fetchone()
        assert agg_row is not None

        total_runs = int(agg_row[0])
        passed_runs = int(agg_row[1])
        pass_rate = float(passed_runs / total_runs) if total_runs > 0 else 0.0

        top_rule_rows = conn.execute(
            """
            SELECT rule_id, COUNT(*) AS edit_count
            FROM file_edits
            WHERE applied = TRUE
            GROUP BY rule_id
            ORDER BY edit_count DESC, rule_id ASC
            LIMIT 10
            """
        ).fetchall()

        top_culprit_rows = conn.execute(
            """
            SELECT bisected_culprit, COUNT(*) AS culprit_count
            FROM migration_runs
            WHERE bisected_culprit IS NOT NULL AND bisected_culprit <> ''
            GROUP BY bisected_culprit
            ORDER BY culprit_count DESC, bisected_culprit ASC
            LIMIT 10
            """
        ).fetchall()

        gov_event_rows = conn.execute(
            """
            SELECT action, COUNT(*) AS action_count
            FROM governor_events
            GROUP BY action
            ORDER BY action_count DESC, action ASC
            """
        ).fetchall()

        return {
            "total_runs": total_runs,
            "passed_runs": passed_runs,
            "pass_rate": pass_rate,
            "clean_pass": int(agg_row[2]),
            "repaired_pass": int(agg_row[3]),
            "partial_bisected_pass": int(agg_row[4]),
            "aborted_by_governor": int(agg_row[5]),
            "baseline_failed": int(agg_row[6]),
            "no_changes": int(agg_row[7]),
            "failed": int(agg_row[8]),
            "total_files_scanned": int(agg_row[9]),
            "total_files_changed": int(agg_row[10]),
            "total_rules_applied": int(agg_row[11]),
            "total_tokens_used": float(agg_row[12]),
            "total_tokens_saved": float(agg_row[13]),
            "total_diff_lines_added": int(agg_row[14]),
            "total_diff_lines_removed": int(agg_row[15]),
            "median_duration_sec": float(agg_row[16]),
            "top_rule_ids": [
                {"rule_id": str(rule_id), "count": int(count)} for rule_id, count in top_rule_rows
            ],
            "top_culprit_files": [
                {"culprit_file": str(culprit), "count": int(count)}
                for culprit, count in top_culprit_rows
            ],
            "governor_event_counts": {str(action): int(count) for action, count in gov_event_rows},
        }

    def export_json(self, out_path: Path) -> Path:
        """Export aggregate summary metrics and all migration runs as formatted JSON."""
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary_metrics(),
            "runs": self.list_runs(limit=None),
        }
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return target

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> MigrationLedger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
