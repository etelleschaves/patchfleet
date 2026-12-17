"""Tests for the standalone HTML report generator."""

from __future__ import annotations

import re
from pathlib import Path

from patchfleet.models import FileEdit, MigrationRunRecord, MigrationStatus
from patchfleet.report import compute_kpis, render_html_report


def _make_run(
    *,
    run_id: str,
    repo_name: str,
    status: MigrationStatus,
    pack_name: str = "pydantic-v2",
    files_scanned: int = 10,
    files_changed: int = 2,
    rules_applied: int = 3,
    repair_attempts: int = 0,
    aborted_by_stopcast: bool = False,
    bisected_culprit: str | None = None,
    checkpoint_sha: str | None = None,
    est_tokens_used: float = 1200.0,
    est_tokens_saved: float = 0.0,
    diff_lines_added: int = 8,
    diff_lines_removed: int = 4,
    verify_ok: bool = True,
    notes: str = "",
    edits: list[FileEdit] | None = None,
    unified_diff: str = "",
    duration_sec: float = 4.5,
) -> MigrationRunRecord:
    return MigrationRunRecord(
        run_id=run_id,
        repo_name=repo_name,
        pack_name=pack_name,
        status=status,
        started_at="2026-12-17T10:00:00Z",
        finished_at="2026-12-17T10:00:04Z",
        duration_sec=duration_sec,
        files_scanned=files_scanned,
        files_changed=files_changed,
        rules_applied=rules_applied,
        baseline_tests_ok=status != "baseline_failed",
        post_codemod_tests_ok=status == "clean_pass",
        final_tests_ok=status in {"clean_pass", "repaired_pass", "partial_bisected_pass"},
        repair_attempts=repair_attempts,
        aborted_by_stopcast=aborted_by_stopcast,
        bisected_culprit=bisected_culprit,
        checkpoint_sha=checkpoint_sha,
        est_tokens_used=est_tokens_used,
        est_tokens_saved=est_tokens_saved,
        diff_lines_added=diff_lines_added,
        diff_lines_removed=diff_lines_removed,
        verify_ok=verify_ok,
        notes=notes,
        edits=edits or [],
        unified_diff=unified_diff,
    )


def test_render_all_status_badges_and_offline_standalone() -> None:
    statuses: list[MigrationStatus] = [
        "clean_pass",
        "repaired_pass",
        "partial_bisected_pass",
        "aborted_by_governor",
        "baseline_failed",
        "failed",
        "no_changes",
    ]
    runs = [
        _make_run(
            run_id=f"run-{idx}",
            repo_name=f"service-{status}",
            status=status,
            aborted_by_stopcast=(status == "aborted_by_governor"),
            bisected_culprit="src/bad.py" if status == "partial_bisected_pass" else None,
            est_tokens_saved=4200.0 if status == "aborted_by_governor" else 0.0,
        )
        for idx, status in enumerate(statuses)
    ]

    html_doc = render_html_report(runs)

    assert html_doc.startswith("<!DOCTYPE html>")
    assert "</html>" in html_doc

    # Verify every status badge class and label appears.
    for status in statuses:
        assert f'class="badge badge-{status}"' in html_doc
        assert f'data-status="{status}"' in html_doc

    # Verify offline self-containment: no external CDN script/stylesheet links.
    assert not re.search(r"<script[^>]+src=", html_doc, flags=re.IGNORECASE)
    assert not re.search(r"<link[^>]+href=", html_doc, flags=re.IGNORECASE)

    # Verify all 6 executive KPI labels are present.
    for label in (
        "Repos Migrated",
        "Pass Rate",
        "Files Transformed",
        "Rules Applied",
        "Bisected Culprits",
        "Stopcast Tokens Saved",
    ):
        assert label in html_doc


def test_html_escaping_in_diffs_and_metadata() -> None:
    malicious_diff = "\n".join(
        [
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -1,3 +1,3 @@",
            " def render():",
            "-    return '<script>alert(\"old\")</script>'",
            "+    return '<script>alert(\"new\")</script>'",
        ]
    )
    run = _make_run(
        run_id="run-xss",
        repo_name="repo<script>evil()</script>",
        status="clean_pass",
        bisected_culprit="pkg/<img src=x onerror=alert(1)>.py",
        notes="Check <b>tag</b> & <script>bad()</script>",
        edits=[
            FileEdit(
                path="app.py",
                rule_id="pydantic-v2-validator",
                description="Replace <script>validator</script>",
                line_start=1,
                line_end=3,
            )
        ],
        unified_diff=malicious_diff,
    )

    html_doc = render_html_report([run])

    # Raw injected tags must never appear unescaped.
    assert "<script>alert(" not in html_doc
    assert "<script>evil()" not in html_doc
    assert "<script>bad()" not in html_doc
    assert "<script>validator" not in html_doc
    assert "<img src=x onerror=" not in html_doc

    # Escaped diff lines must appear inside green/red/hunk/meta spans.
    assert 'class="diff-line diff-meta">--- a/app.py</span>' in html_doc
    assert 'class="diff-line diff-meta">+++ b/app.py</span>' in html_doc
    assert 'class="diff-line diff-hunk">@@ -1,3 +1,3 @@</span>' in html_doc
    assert (
        'class="diff-line diff-del">'
        "-    return &#x27;&lt;script&gt;alert(&quot;old&quot;)&lt;/script&gt;&#x27;</span>"
        in html_doc
    )
    assert (
        'class="diff-line diff-add">'
        "+    return &#x27;&lt;script&gt;alert(&quot;new&quot;)&lt;/script&gt;&#x27;</span>"
        in html_doc
    )
    assert '<details class="diff-card"' in html_doc


def test_kpi_calculations_and_rule_breakdown() -> None:
    runs = [
        _make_run(
            run_id="r1",
            repo_name="alpha",
            status="clean_pass",
            files_scanned=20,
            files_changed=5,
            rules_applied=4,
            est_tokens_saved=0.0,
            edits=[
                FileEdit(path="a.py", rule_id="rule-a", description="Rule A"),
                FileEdit(path="b.py", rule_id="rule-a", description="Rule A"),
                FileEdit(path="c.py", rule_id="rule-b", description="Rule B"),
                FileEdit(path="d.py", rule_id="rule-skipped", description="Skipped", applied=False),
            ],
        ),
        _make_run(
            run_id="r2",
            repo_name="beta",
            status="partial_bisected_pass",
            files_scanned=15,
            files_changed=3,
            rules_applied=0,  # Should fall back to counting applied edits (2)
            bisected_culprit="src/legacy.py",
            est_tokens_saved=1500.0,
            edits=[
                FileEdit(path="x.py", rule_id="rule-a", description="Rule A"),
                FileEdit(path="y.py", rule_id="rule-c", description="Rule C"),
            ],
        ),
        _make_run(
            run_id="r3",
            repo_name="gamma",
            status="aborted_by_governor",
            files_scanned=10,
            files_changed=1,
            rules_applied=1,
            aborted_by_stopcast=True,
            est_tokens_saved=8500.0,
        ),
        _make_run(
            run_id="r4",
            repo_name="delta",
            status="failed",
            files_scanned=5,
            files_changed=0,
            rules_applied=0,
            verify_ok=False,
        ),
    ]

    kpis = compute_kpis(runs)
    assert kpis.total_repos == 4
    assert kpis.passed_repos == 2
    assert kpis.pass_rate_pct == 50.0
    assert kpis.files_transformed == 9
    assert kpis.files_scanned == 50
    assert kpis.rules_applied == 7  # 4 + 2 (fallback) + 1 + 0
    assert kpis.bisected_culprits == 1
    assert kpis.tokens_saved == 10000.0
    assert kpis.aborted_by_stopcast == 1

    html_doc = render_html_report(runs)
    assert "2 / 4" in html_doc
    assert "50.0%" in html_doc
    assert "10,000" in html_doc
    assert "src/legacy.py" in html_doc

    # Rule-frequency breakdown should include rule-a (3), rule-b (1), rule-c (1), exclude skipped.
    assert '<code class="rule-id">rule-a</code>' in html_doc
    assert '<code class="rule-id">rule-b</code>' in html_doc
    assert '<code class="rule-id">rule-c</code>' in html_doc
    assert '<code class="rule-id">rule-skipped</code>' not in html_doc
    assert html_doc.index('rule-id">rule-a') < html_doc.index('rule-id">rule-b')


def test_summary_overrides_and_empty_runs() -> None:
    empty_html = render_html_report([])
    assert "0.0%" in empty_html
    assert "No migration runs to display." in empty_html

    summary_html = render_html_report(
        [],
        summary={
            "title": "Fleet Q4 Report",
            "total_runs": 10,
            "passed_runs": 9,
            "pass_rate": 0.9,
            "files_transformed": 42,
            "rules_applied": 128,
            "bisected_culprits": 2,
            "stopcast_tokens_saved": 25000,
            "rule_counts": {"typing-union-pipe": 80, "pydantic-model-config": 48},
        },
    )
    assert "Fleet Q4 Report" in summary_html
    assert "9 / 10" in summary_html
    assert "90.0%" in summary_html
    assert "42" in summary_html
    assert "128" in summary_html
    assert "25,000" in summary_html
    assert '<code class="rule-id">typing-union-pipe</code>' in summary_html


def test_write_report_to_disk(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "reports" / "migration_report.html"
    runs = [
        _make_run(
            run_id="disk-1",
            repo_name="payments-api",
            status="repaired_pass",
            repair_attempts=2,
            unified_diff="--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-old\n+new\n",
        )
    ]

    rendered = render_html_report(runs, out_path=out_file)

    assert out_file.exists()
    written = out_file.read_text(encoding="utf-8")
    assert written == rendered
    assert "payments-api" in written
    assert "badge-repaired_pass" in written
