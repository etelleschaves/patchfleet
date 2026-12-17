"""Shared data contracts across all patchfleet subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

MigrationStatus = Literal[
    "clean_pass",
    "repaired_pass",
    "partial_bisected_pass",
    "aborted_by_governor",
    "baseline_failed",
    "no_changes",
    "failed",
]

GovernorAction = Literal["continue", "checkpoint", "abort", "escalate"]


@dataclass(slots=True)
class RepoSpec:
    """Target repository specification for a migration run."""

    name: str
    path_or_url: str
    ref: str = "HEAD"
    test_cmd: list[str] = field(default_factory=lambda: ["pytest", "-q"])
    python_bin: str | None = None
    timeout_sec: int = 180


@dataclass(slots=True)
class FileEdit:
    """Single rule-level codemod edit applied to a Python file."""

    path: str
    rule_id: str
    description: str
    line_start: int = 1
    line_end: int = 1
    applied: bool = True


@dataclass(slots=True)
class CodemodResult:
    """Result of applying a codemod pack to a single file."""

    path: str
    changed: bool
    original_code: str
    transformed_code: str
    edits: list[FileEdit] = field(default_factory=list)
    error: str | None = None


@dataclass(slots=True)
class ScanSummary:
    """Static dependency-graph & migration-hotspot scan of a repository."""

    repo_root: str
    python_files: list[str]
    topological_order: list[str]
    import_edges: dict[str, list[str]]
    pydantic_v1_hits: dict[str, list[str]]
    legacy_typing_hits: dict[str, list[str]]
    cycles_broken: int = 0


@dataclass(slots=True)
class TestRunResult:
    """Structured outcome of running a repository's test suite in an isolated worktree."""

    __test__ = False

    passed: bool
    exit_code: int
    duration_sec: float
    n_passed: int = 0
    n_failed: int = 0
    n_errors: int = 0
    failing_tests: list[str] = field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""
    timed_out: bool = False


@dataclass(slots=True)
class BisectResult:
    """Result of binary-search git-bisect culprit isolation over per-file migration commits."""

    culprit_commit: str | None
    culprit_file: str | None
    culprit_rule_ids: list[str] = field(default_factory=list)
    steps_taken: int = 0
    reverted_culprits: list[str] = field(default_factory=list)
    restored_clean: bool = False


@dataclass(slots=True)
class SupervisorDecision:
    """Runtime decision issued by the stopcast conformal governor during migration/repair."""

    step_idx: int
    action: GovernorAction
    fail_score: float
    threshold: float
    p_value: float
    rollback_step: int | None = None
    checkpoint_sha: str | None = None
    reason: str = ""


@dataclass(slots=True)
class VerifyReport:
    """Post-migration syntax, lint-diff, secret-scan, and unified diff verification."""

    syntax_ok: bool
    ruff_ok: bool
    secret_scan_ok: bool
    new_lint_issues: list[str] = field(default_factory=list)
    secret_findings: list[str] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)
    diff_lines_added: int = 0
    diff_lines_removed: int = 0
    unified_diff: str = ""

    @property
    def ok(self) -> bool:
        return self.syntax_ok and self.ruff_ok and self.secret_scan_ok


@dataclass(slots=True)
class MigrationRunRecord:
    """Full auditable telemetry record persisted to the DuckDB ROI ledger."""

    run_id: str
    repo_name: str
    pack_name: str
    status: MigrationStatus
    started_at: str
    finished_at: str
    duration_sec: float
    files_scanned: int = 0
    files_changed: int = 0
    rules_applied: int = 0
    baseline_tests_ok: bool = False
    post_codemod_tests_ok: bool = False
    final_tests_ok: bool = False
    repair_attempts: int = 0
    aborted_by_stopcast: bool = False
    bisected_culprit: str | None = None
    checkpoint_sha: str | None = None
    est_tokens_used: float = 0.0
    est_tokens_saved: float = 0.0
    diff_lines_added: int = 0
    diff_lines_removed: int = 0
    verify_ok: bool = True
    notes: str = ""
    edits: list[FileEdit] = field(default_factory=list)
    unified_diff: str = ""
