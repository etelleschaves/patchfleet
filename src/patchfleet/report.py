"""Zero-dependency standalone HTML report generator for PatchFleet migration runs."""

from __future__ import annotations

import html
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from patchfleet.models import MigrationRunRecord

PASS_STATUSES: frozenset[str] = frozenset(
    {
        "clean_pass",
        "repaired_pass",
        "partial_bisected_pass",
    }
)

STATUS_DESCRIPTIONS: dict[str, str] = {
    "clean_pass": "Codemod applied and test suite passed cleanly without repairs",
    "repaired_pass": "Test suite passed after automated repair iterations",
    "partial_bisected_pass": "Passed after git-bisect isolated and reverted culprit edits",
    "aborted_by_governor": "Halted early by stopcast conformal governor",
    "baseline_failed": "Repository baseline tests failed before migration",
    "no_changes": "No applicable codemod changes detected",
    "failed": "Migration failed verification or test suite",
}

KNOWN_STATUSES: frozenset[str] = frozenset(STATUS_DESCRIPTIONS.keys())


@dataclass(slots=True)
class ReportKPIs:
    """Aggregated executive KPIs rendered at the top of the HTML report."""

    total_repos: int
    passed_repos: int
    pass_rate_pct: float
    files_transformed: int
    files_scanned: int
    rules_applied: int
    bisected_culprits: int
    tokens_saved: float
    tokens_used: float
    aborted_by_stopcast: int
    total_duration_sec: float


def _esc(value: object) -> str:
    """HTML-escape any value safely for both element content and quoted attributes."""
    return html.escape(str(value), quote=True)


def _pick_summary(summary: dict[str, Any] | None, *keys: str) -> Any | None:
    """Return the first present non-None value from summary matching any candidate key."""
    if not summary:
        return None
    for key in keys:
        if key in summary and summary[key] is not None:
            return summary[key]
    return None


def _run_rules_applied(run: MigrationRunRecord) -> int:
    """Return rules applied for a run, falling back to applied edits if counter is zero."""
    if run.rules_applied:
        return run.rules_applied
    return sum(1 for edit in run.edits if edit.applied)


def compute_kpis(
    runs: list[MigrationRunRecord],
    summary: dict[str, Any] | None = None,
) -> ReportKPIs:
    """Compute executive KPI metrics from runs with optional summary overrides."""
    derived_total = len(runs)
    derived_passed = sum(1 for run in runs if run.status in PASS_STATUSES)
    derived_files_transformed = sum(run.files_changed for run in runs)
    derived_files_scanned = sum(run.files_scanned for run in runs)
    derived_rules_applied = sum(_run_rules_applied(run) for run in runs)
    derived_bisected = sum(1 for run in runs if run.bisected_culprit)
    derived_tokens_saved = sum(run.est_tokens_saved for run in runs)
    derived_tokens_used = sum(run.est_tokens_used for run in runs)
    derived_aborted = sum(
        1 for run in runs if run.aborted_by_stopcast or run.status == "aborted_by_governor"
    )
    derived_duration = sum(run.duration_sec for run in runs)

    total_override = _pick_summary(summary, "total_runs", "total_repos", "repos_migrated")
    passed_override = _pick_summary(summary, "passed_runs", "passed_repos")
    total_repos = int(total_override) if total_override is not None else derived_total
    passed_repos = int(passed_override) if passed_override is not None else derived_passed

    pass_rate_pct_override = _pick_summary(summary, "pass_rate_pct")
    pass_rate_override = _pick_summary(summary, "pass_rate")
    if pass_rate_pct_override is not None:
        pass_rate_pct = float(pass_rate_pct_override)
    elif pass_rate_override is not None:
        raw_rate = float(pass_rate_override)
        pass_rate_pct = raw_rate * 100.0 if 0.0 <= raw_rate <= 1.0 else raw_rate
    else:
        pass_rate_pct = (passed_repos / total_repos * 100.0) if total_repos > 0 else 0.0

    files_override = _pick_summary(
        summary, "files_transformed", "files_changed", "total_files_changed"
    )
    scanned_override = _pick_summary(summary, "files_scanned", "total_files_scanned")
    rules_override = _pick_summary(summary, "rules_applied", "total_rules_applied")
    bisected_override = _pick_summary(
        summary, "bisected_culprits", "culprits_bisected", "total_bisected"
    )
    tokens_saved_override = _pick_summary(
        summary, "stopcast_tokens_saved", "est_tokens_saved", "tokens_saved"
    )
    tokens_used_override = _pick_summary(summary, "est_tokens_used", "tokens_used")
    aborted_override = _pick_summary(summary, "aborted_by_stopcast", "aborted_runs")
    duration_override = _pick_summary(summary, "total_duration_sec", "duration_sec")

    return ReportKPIs(
        total_repos=total_repos,
        passed_repos=passed_repos,
        pass_rate_pct=pass_rate_pct,
        files_transformed=(
            int(files_override) if files_override is not None else derived_files_transformed
        ),
        files_scanned=(
            int(scanned_override) if scanned_override is not None else derived_files_scanned
        ),
        rules_applied=(
            int(rules_override) if rules_override is not None else derived_rules_applied
        ),
        bisected_culprits=(
            int(bisected_override) if bisected_override is not None else derived_bisected
        ),
        tokens_saved=(
            float(tokens_saved_override)
            if tokens_saved_override is not None
            else derived_tokens_saved
        ),
        tokens_used=(
            float(tokens_used_override) if tokens_used_override is not None else derived_tokens_used
        ),
        aborted_by_stopcast=(
            int(aborted_override) if aborted_override is not None else derived_aborted
        ),
        total_duration_sec=(
            float(duration_override) if duration_override is not None else derived_duration
        ),
    )


def _compute_rule_frequencies(
    runs: list[MigrationRunRecord],
    summary: dict[str, Any] | None = None,
) -> tuple[list[tuple[str, int, str]], int]:
    """Aggregate applied codemod rule frequencies across all runs."""
    counts: Counter[str] = Counter()
    descriptions: dict[str, str] = {}

    for run in runs:
        for edit in run.edits:
            if not edit.applied:
                continue
            counts[edit.rule_id] += 1
            if edit.rule_id not in descriptions and edit.description:
                descriptions[edit.rule_id] = edit.description

    if not counts and summary and isinstance(summary.get("rule_counts"), dict):
        for rule_id, count in summary["rule_counts"].items():
            counts[str(rule_id)] += int(count)

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    total = sum(counts.values())
    rows = [(rule_id, count, descriptions.get(rule_id, "")) for rule_id, count in ordered]
    return rows, total


def _render_status_badge(status: str) -> str:
    """Render a color-coded pill badge for a migration status."""
    safe_status = _esc(status)
    css_status = status if status in KNOWN_STATUSES else "unknown"
    title = _esc(STATUS_DESCRIPTIONS.get(status, f"Status: {status}"))
    return (
        f'<span class="badge badge-{css_status}" '
        f'data-status="{safe_status}" title="{title}">{safe_status}</span>'
    )


def _render_unified_diff(unified_diff: str) -> str:
    """Render a unified diff with safe HTML escaping and +/- line highlighting."""
    if not unified_diff or not unified_diff.strip():
        return '<p class="empty-state">No unified diff recorded for this repository.</p>'

    rendered_lines: list[str] = []
    for raw_line in unified_diff.splitlines():
        escaped = _esc(raw_line)
        if raw_line.startswith(("diff --git ", "index ", "+++ ", "--- ")):
            css_class = "diff-meta"
        elif raw_line.startswith("@@"):
            css_class = "diff-hunk"
        elif raw_line.startswith("+"):
            css_class = "diff-add"
        elif raw_line.startswith("-"):
            css_class = "diff-del"
        else:
            css_class = "diff-ctx"
        rendered_lines.append(f'<span class="diff-line {css_class}">{escaped}</span>')

    return (
        '<div class="diff-viewer"><pre class="diff-code">'
        + "\n".join(rendered_lines)
        + "</pre></div>"
    )


def _render_kpi_strip(kpis: ReportKPIs) -> str:
    """Render the executive KPI strip cards."""
    repos_display = f"{kpis.passed_repos:,} / {kpis.total_repos:,}" if kpis.total_repos > 0 else "0"
    repos_sub = f"{kpis.total_repos:,} total run" + ("" if kpis.total_repos == 1 else "s")
    pass_tone = (
        "kpi-good"
        if kpis.pass_rate_pct >= 80.0
        else ("kpi-warn" if kpis.pass_rate_pct >= 50.0 else "kpi-bad")
    )
    if kpis.total_repos == 0:
        pass_tone = "kpi-neutral"

    tokens_saved_fmt = f"{int(round(kpis.tokens_saved)):,}"
    tokens_sub = f"{kpis.aborted_by_stopcast:,} governor abort" + (
        "" if kpis.aborted_by_stopcast == 1 else "s"
    )
    if kpis.tokens_used > 0:
        tokens_sub += f" · {int(round(kpis.tokens_used)):,} used"

    cards = [
        ("Repos Migrated", repos_display, repos_sub, "kpi-neutral"),
        ("Pass Rate", f"{kpis.pass_rate_pct:.1f}%", f"{kpis.passed_repos:,} passed", pass_tone),
        (
            "Files Transformed",
            f"{kpis.files_transformed:,}",
            f"{kpis.files_scanned:,} scanned",
            "kpi-neutral",
        ),
        (
            "Rules Applied",
            f"{kpis.rules_applied:,}",
            f"{kpis.total_duration_sec:.1f}s total runtime",
            "kpi-neutral",
        ),
        (
            "Bisected Culprits",
            f"{kpis.bisected_culprits:,}",
            "isolated via git-bisect",
            "kpi-warn" if kpis.bisected_culprits > 0 else "kpi-neutral",
        ),
        (
            "Stopcast Tokens Saved",
            tokens_saved_fmt,
            tokens_sub,
            "kpi-accent" if kpis.tokens_saved > 0 else "kpi-neutral",
        ),
    ]

    parts: list[str] = ['<section class="kpi-strip" aria-label="Executive KPIs">']
    for label, value, subtext, tone in cards:
        parts.append(
            f'<div class="kpi-card {tone}">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-value">{_esc(value)}</div>'
            f'<div class="kpi-sub">{_esc(subtext)}</div>'
            f"</div>"
        )
    parts.append("</section>")
    return "\n".join(parts)


def _render_rule_breakdown(
    rule_rows: list[tuple[str, int, str]],
    total_rule_hits: int,
) -> str:
    """Render the horizontal CSS bar breakdown of applied codemod rules."""
    parts: list[str] = [
        '<section class="card" aria-labelledby="rules-heading">',
        '<div class="card-header">',
        '<h2 id="rules-heading">Rule-Frequency Breakdown</h2>',
        f'<span class="meta-pill">{total_rule_hits:,} applied edit'
        + ("" if total_rule_hits == 1 else "s")
        + "</span>",
        "</div>",
    ]
    if not rule_rows:
        parts.append('<p class="empty-state">No codemod rule edits recorded in this report.</p>')
        parts.append("</section>")
        return "\n".join(parts)

    max_count = rule_rows[0][1]
    parts.append('<div class="rule-bars">')
    for rule_id, count, description in rule_rows:
        bar_pct = max(2.0, (count / max_count) * 100.0) if max_count > 0 else 0.0
        share_pct = (count / total_rule_hits) * 100.0 if total_rule_hits > 0 else 0.0
        desc_html = f'<span class="rule-desc">{_esc(description)}</span>' if description else ""
        parts.append(
            '<div class="rule-row">'
            '<div class="rule-meta">'
            f'<code class="rule-id">{_esc(rule_id)}</code>'
            f"{desc_html}"
            "</div>"
            '<div class="rule-bar-track">'
            f'<div class="rule-bar-fill" style="width: {bar_pct:.1f}%"></div>'
            "</div>"
            f'<div class="rule-count">{count:,} <span class="muted">({share_pct:.1f}%)</span></div>'
            "</div>"
        )
    parts.append("</div>")
    parts.append("</section>")
    return "\n".join(parts)


def _render_repo_table(runs: list[MigrationRunRecord]) -> str:
    """Render the sortable per-repository migration summary table."""
    parts: list[str] = [
        '<section class="card" aria-labelledby="repos-heading">',
        '<div class="card-header">',
        '<h2 id="repos-heading">Per-Repository Results</h2>',
        '<span class="hint">Click column headers to sort</span>',
        "</div>",
    ]
    if not runs:
        parts.append('<p class="empty-state">No migration runs to display.</p>')
        parts.append("</section>")
        return "\n".join(parts)

    headers = [
        ("Repository", "text"),
        ("Pack", "text"),
        ("Status", "text"),
        ("Files", "num"),
        ("Rules", "num"),
        ("Diff", "num"),
        ("Repairs", "num"),
        ("Culprit", "text"),
        ("Verify", "text"),
        ("Tokens Saved", "num"),
        ("Duration", "num"),
    ]
    parts.append('<div class="table-wrap"><table class="repo-table" id="repo-table"><thead><tr>')
    for idx, (label, sort_type) in enumerate(headers):
        num_class = " num" if sort_type == "num" else ""
        parts.append(
            f'<th class="sortable{num_class}" data-col="{idx}" data-type="{sort_type}" '
            f'tabindex="0" role="button" aria-sort="none">'
            f'{_esc(label)} <span class="sort-icon" aria-hidden="true">↕</span></th>'
        )
    parts.append("</tr></thead><tbody>")

    for run_idx, run in enumerate(runs):
        rules_count = _run_rules_applied(run)
        diff_total = run.diff_lines_added + run.diff_lines_removed
        culprit_html = (
            f'<code class="culprit-code">{_esc(run.bisected_culprit)}</code>'
            if run.bisected_culprit
            else '<span class="muted">—</span>'
        )
        verify_html = (
            '<span class="verify-pill verify-ok">OK</span>'
            if run.verify_ok
            else '<span class="verify-pill verify-fail">FAIL</span>'
        )
        parts.append(
            "<tr>"
            f'<td data-sort="{_esc(run.repo_name.lower())}">'
            f'<a class="repo-link" href="#diff-run-{run_idx}">{_esc(run.repo_name)}</a>'
            f'<div class="run-sub">{_esc(run.run_id)}</div>'
            "</td>"
            f'<td data-sort="{_esc(run.pack_name.lower())}"><code>{_esc(run.pack_name)}</code></td>'
            f'<td data-sort="{_esc(run.status)}">{_render_status_badge(run.status)}</td>'
            f'<td class="num" data-sort="{run.files_changed}">'
            f'{run.files_changed:,} <span class="muted">/ {run.files_scanned:,}</span></td>'
            f'<td class="num" data-sort="{rules_count}">{rules_count:,}</td>'
            f'<td class="num" data-sort="{diff_total}">'
            f'<span class="diff-stat-add">+{run.diff_lines_added:,}</span> '
            f'<span class="diff-stat-del">-{run.diff_lines_removed:,}</span></td>'
            f'<td class="num" data-sort="{run.repair_attempts}">{run.repair_attempts:,}</td>'
            f'<td data-sort="{_esc(run.bisected_culprit or "")}">{culprit_html}</td>'
            f'<td data-sort="{"1" if run.verify_ok else "0"}">{verify_html}</td>'
            f'<td class="num" data-sort="{run.est_tokens_saved:.2f}">'
            f"{int(round(run.est_tokens_saved)):,}</td>"
            f'<td class="num" data-sort="{run.duration_sec:.4f}">{run.duration_sec:.2f}s</td>'
            "</tr>"
        )

    parts.append("</tbody></table></div></section>")
    return "\n".join(parts)


def _render_diff_section(runs: list[MigrationRunRecord]) -> str:
    """Render expandable <details> unified diff viewers for each repository run."""
    parts: list[str] = [
        '<section class="card" aria-labelledby="diffs-heading">',
        '<div class="card-header">',
        '<h2 id="diffs-heading">Repository Unified Diffs</h2>',
        '<div class="diff-controls">'
        '<button type="button" class="btn" id="expand-all">Expand All</button>'
        '<button type="button" class="btn" id="collapse-all">Collapse All</button>'
        "</div>",
        "</div>",
    ]
    if not runs:
        parts.append('<p class="empty-state">No repository diffs available.</p>')
        parts.append("</section>")
        return "\n".join(parts)

    parts.append('<div class="diff-list">')
    for run_idx, run in enumerate(runs):
        rules_count = _run_rules_applied(run)
        meta_items: list[str] = [
            f"<span><strong>Run ID:</strong> <code>{_esc(run.run_id)}</code></span>",
            f"<span><strong>Pack:</strong> <code>{_esc(run.pack_name)}</code></span>",
            f"<span><strong>Window:</strong> {_esc(run.started_at)} → {_esc(run.finished_at)}</span>",
            f"<span><strong>Tests:</strong> baseline={'pass' if run.baseline_tests_ok else 'fail'} · "
            f"post-codemod={'pass' if run.post_codemod_tests_ok else 'fail'} · "
            f"final={'pass' if run.final_tests_ok else 'fail'}</span>",
        ]
        if run.bisected_culprit:
            meta_items.append(
                f"<span><strong>Bisected Culprit:</strong> <code>{_esc(run.bisected_culprit)}</code></span>"
            )
        if run.checkpoint_sha:
            meta_items.append(
                f"<span><strong>Checkpoint:</strong> <code>{_esc(run.checkpoint_sha)}</code></span>"
            )
        if run.aborted_by_stopcast:
            meta_items.append("<span><strong>Stopcast:</strong> governor aborted</span>")

        notes_html = (
            f'<div class="run-notes"><strong>Notes:</strong> {_esc(run.notes)}</div>'
            if run.notes
            else ""
        )

        edits_html = ""
        if run.edits:
            edit_rows = "".join(
                "<li>"
                f"<code>{_esc(edit.rule_id)}</code> "
                f'<span class="muted">{_esc(edit.path)}:{edit.line_start}-{edit.line_end}</span>'
                + (f" — {_esc(edit.description)}" if edit.description else "")
                + ("" if edit.applied else ' <span class="muted">(skipped)</span>')
                + "</li>"
                for edit in run.edits
            )
            edits_html = f'<div class="edits-box"><strong>Edits ({len(run.edits)}):</strong><ul>{edit_rows}</ul></div>'

        parts.append(
            f'<details class="diff-card" id="diff-run-{run_idx}">'
            "<summary>"
            '<span class="summary-left">'
            f'<span class="repo-title">{_esc(run.repo_name)}</span>'
            f"{_render_status_badge(run.status)}"
            "</span>"
            '<span class="summary-right">'
            f'<span class="muted">{run.files_changed:,} files · {rules_count:,} rules</span>'
            f'<span class="diff-stat-add">+{run.diff_lines_added:,}</span>'
            f'<span class="diff-stat-del">-{run.diff_lines_removed:,}</span>'
            "</span>"
            "</summary>"
            '<div class="diff-body">'
            f'<div class="diff-meta-bar">{"".join(meta_items)}</div>'
            f"{notes_html}"
            f"{edits_html}"
            f"{_render_unified_diff(run.unified_diff)}"
            "</div>"
            "</details>"
        )

    parts.append("</div></section>")
    return "\n".join(parts)


_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --border: #e2e8f0;
  --text: #0f172a;
  --muted: #64748b;
  --accent: #4f46e5;
  --accent-soft: #eef2ff;
  --good-bg: #dcfce7;
  --good-fg: #166534;
  --repaired-bg: #ccfbf1;
  --repaired-fg: #115e59;
  --warn-bg: #fef3c7;
  --warn-fg: #92400e;
  --governor-bg: #f3e8ff;
  --governor-fg: #6b21a8;
  --bad-bg: #fee2e2;
  --bad-fg: #991b1b;
  --neutral-bg: #e2e8f0;
  --neutral-fg: #334155;
  --diff-add-bg: #ecfdf5;
  --diff-add-fg: #065f46;
  --diff-del-bg: #fef2f2;
  --diff-del-fg: #991b1b;
  --diff-hunk-bg: #eff6ff;
  --diff-hunk-fg: #1d4ed8;
  --sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
}

.container {
  max-width: 1280px;
  margin: 0 auto;
  padding: 28px 20px 56px;
}

.page-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 12px;
  margin-bottom: 24px;
  padding-bottom: 16px;
  border-bottom: 1px solid var(--border);
}

.page-header h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 700;
  letter-spacing: -0.02em;
}

.page-subtitle {
  margin: 4px 0 0;
  color: var(--muted);
  font-size: 13px;
}

.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 14px;
  margin-bottom: 24px;
}

.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-top: 3px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.kpi-good { border-top-color: #16a34a; }
.kpi-warn { border-top-color: #d97706; }
.kpi-bad { border-top-color: #dc2626; }
.kpi-accent { border-top-color: var(--accent); }
.kpi-neutral { border-top-color: #64748b; }

.kpi-label {
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}

.kpi-value {
  margin-top: 6px;
  font-size: 26px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
}

.kpi-sub {
  margin-top: 4px;
  font-size: 12px;
  color: var(--muted);
}

.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
  margin-bottom: 22px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}

.card-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
}

.card-header h2 {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
}

.hint, .muted { color: var(--muted); }
.hint { font-size: 12px; }

.meta-pill {
  font-size: 12px;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--surface-alt);
  color: var(--neutral-fg);
}

.table-wrap {
  overflow-x: auto;
}

.repo-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

.repo-table th, .repo-table td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: middle;
  white-space: nowrap;
}

.repo-table th {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  background: var(--surface-alt);
  user-select: none;
}

.repo-table th.sortable { cursor: pointer; }
.repo-table th.sortable:hover { color: var(--text); }
.repo-table th.num, .repo-table td.num { text-align: right; }

.repo-table tbody tr:hover { background: #f8fafc; }

.sort-icon {
  font-size: 11px;
  opacity: 0.6;
  margin-left: 2px;
}

.repo-link {
  color: var(--accent);
  font-weight: 600;
  text-decoration: none;
}
.repo-link:hover { text-decoration: underline; }

.run-sub {
  font-family: var(--mono);
  font-size: 11px;
  color: var(--muted);
}

code {
  font-family: var(--mono);
  font-size: 12px;
  background: var(--surface-alt);
  padding: 1px 5px;
  border-radius: 4px;
}

.culprit-code {
  background: var(--warn-bg);
  color: var(--warn-fg);
}

.badge {
  display: inline-block;
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 600;
  padding: 3px 9px;
  border-radius: 999px;
  letter-spacing: 0.01em;
}

.badge-clean_pass { background: var(--good-bg); color: var(--good-fg); }
.badge-repaired_pass { background: var(--repaired-bg); color: var(--repaired-fg); }
.badge-partial_bisected_pass { background: var(--warn-bg); color: var(--warn-fg); }
.badge-aborted_by_governor { background: var(--governor-bg); color: var(--governor-fg); }
.badge-baseline_failed { background: #ffe4e6; color: #9f1239; }
.badge-failed { background: var(--bad-bg); color: var(--bad-fg); }
.badge-no_changes { background: var(--neutral-bg); color: var(--neutral-fg); }
.badge-unknown { background: var(--neutral-bg); color: var(--neutral-fg); }

.verify-pill {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 4px;
}
.verify-ok { background: var(--good-bg); color: var(--good-fg); }
.verify-fail { background: var(--bad-bg); color: var(--bad-fg); }

.diff-stat-add { color: var(--diff-add-fg); font-family: var(--mono); font-weight: 600; }
.diff-stat-del { color: var(--diff-del-fg); font-family: var(--mono); font-weight: 600; }

.rule-bars {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.rule-row {
  display: grid;
  grid-template-columns: minmax(200px, 1.3fr) minmax(140px, 2fr) 110px;
  align-items: center;
  gap: 12px;
}

.rule-meta {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.rule-id {
  align-self: flex-start;
  font-weight: 600;
}

.rule-desc {
  font-size: 12px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.rule-bar-track {
  height: 12px;
  background: var(--surface-alt);
  border-radius: 999px;
  overflow: hidden;
}

.rule-bar-fill {
  height: 100%;
  background: linear-gradient(90deg, #4f46e5, #0ea5e9);
  border-radius: 999px;
}

.rule-count {
  text-align: right;
  font-family: var(--mono);
  font-size: 12px;
  font-weight: 600;
}

.diff-controls {
  display: flex;
  gap: 8px;
}

.btn {
  appearance: none;
  background: var(--surface-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.btn:hover { background: var(--border); }

.diff-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.diff-card {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
  overflow: hidden;
}

.diff-card summary {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 12px 14px;
  background: var(--surface-alt);
  cursor: pointer;
  list-style: none;
}

.diff-card summary::-webkit-details-marker { display: none; }

.diff-card summary::before {
  content: "▸";
  font-size: 12px;
  color: var(--muted);
  margin-right: 6px;
}

.diff-card[open] summary::before { content: "▾"; }

.summary-left, .summary-right {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}

.repo-title {
  font-weight: 700;
  font-size: 14px;
}

.diff-body {
  padding: 14px;
  border-top: 1px solid var(--border);
}

.diff-meta-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 18px;
  font-size: 12px;
  color: var(--muted);
  margin-bottom: 10px;
}

.diff-meta-bar strong { color: var(--text); }

.run-notes {
  background: var(--accent-soft);
  border-left: 3px solid var(--accent);
  padding: 8px 12px;
  border-radius: 4px;
  font-size: 13px;
  margin-bottom: 10px;
}

.edits-box {
  font-size: 12px;
  margin-bottom: 12px;
}

.edits-box ul {
  margin: 6px 0 0;
  padding-left: 18px;
}

.edits-box li { margin-bottom: 3px; }

.diff-viewer {
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow-x: auto;
  background: #ffffff;
}

.diff-code {
  margin: 0;
  padding: 8px 0;
  font-family: var(--mono);
  font-size: 12px;
  line-height: 1.45;
}

.diff-line {
  display: block;
  padding: 0 12px;
  white-space: pre;
}

.diff-add { background: var(--diff-add-bg); color: var(--diff-add-fg); }
.diff-del { background: var(--diff-del-bg); color: var(--diff-del-fg); }
.diff-hunk { background: var(--diff-hunk-bg); color: var(--diff-hunk-fg); font-weight: 600; }
.diff-meta { background: var(--surface-alt); color: var(--muted); font-weight: 600; }
.diff-ctx { color: var(--text); }

.empty-state {
  margin: 8px 0 0;
  color: var(--muted);
  font-style: italic;
}

.page-footer {
  margin-top: 28px;
  text-align: center;
  font-size: 12px;
  color: var(--muted);
}

@media (max-width: 720px) {
  .rule-row { grid-template-columns: 1fr; gap: 4px; }
  .rule-count { text-align: left; }
}
""".strip()


_JS = """
(function () {
  var table = document.getElementById("repo-table");
  if (table) {
    var headers = table.querySelectorAll("th.sortable");
    var tbody = table.querySelector("tbody");
    var sortState = { col: -1, asc: true };

    function sortBy(th) {
      var col = parseInt(th.getAttribute("data-col"), 10);
      var type = th.getAttribute("data-type");
      var asc = sortState.col === col ? !sortState.asc : true;
      sortState = { col: col, asc: asc };

      var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
      rows.sort(function (a, b) {
        var av = a.children[col].getAttribute("data-sort") || "";
        var bv = b.children[col].getAttribute("data-sort") || "";
        if (type === "num") {
          var an = parseFloat(av) || 0;
          var bn = parseFloat(bv) || 0;
          return asc ? an - bn : bn - an;
        }
        return asc ? av.localeCompare(bv) : bv.localeCompare(av);
      });

      rows.forEach(function (row) { tbody.appendChild(row); });
      headers.forEach(function (h) {
        h.setAttribute("aria-sort", "none");
        var icon = h.querySelector(".sort-icon");
        if (icon) icon.textContent = "↕";
      });
      th.setAttribute("aria-sort", asc ? "ascending" : "descending");
      var activeIcon = th.querySelector(".sort-icon");
      if (activeIcon) activeIcon.textContent = asc ? "↑" : "↓";
    }

    headers.forEach(function (th) {
      th.addEventListener("click", function () { sortBy(th); });
      th.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          sortBy(th);
        }
      });
    });
  }

  var expandBtn = document.getElementById("expand-all");
  var collapseBtn = document.getElementById("collapse-all");
  if (expandBtn) {
    expandBtn.addEventListener("click", function () {
      document.querySelectorAll("details.diff-card").forEach(function (el) { el.open = true; });
    });
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", function () {
      document.querySelectorAll("details.diff-card").forEach(function (el) { el.open = false; });
    });
  }
})();
""".strip()


def render_html_report(
    runs: list[MigrationRunRecord],
    summary: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> str:
    """Render a standalone, offline-ready HTML migration report.

    Args:
        runs: Migration run telemetry records to report.
        summary: Optional pre-aggregated summary metrics (e.g., from DuckDB ledger).
        out_path: Optional filesystem path to write the rendered UTF-8 HTML document.

    Returns:
        The complete standalone HTML document as a string.
    """
    kpis = compute_kpis(runs, summary=summary)
    rule_rows, total_rule_hits = _compute_rule_frequencies(runs, summary=summary)

    packs = sorted({run.pack_name for run in runs if run.pack_name})
    pack_label = ", ".join(packs) if packs else "none"
    title_text = (
        str(summary["title"]) if summary and summary.get("title") else "PatchFleet Migration Report"
    )

    document = "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{_esc(title_text)}</title>",
            f"<style>\n{_CSS}\n</style>",
            "</head>",
            "<body>",
            '<main class="container">',
            '<header class="page-header">',
            "<div>",
            f"<h1>{_esc(title_text)}</h1>",
            f'<p class="page-subtitle">Packs: <code>{_esc(pack_label)}</code> · '
            f"{kpis.total_repos:,} repositor"
            + ("y" if kpis.total_repos == 1 else "ies")
            + " evaluated</p>",
            "</div>",
            '<span class="meta-pill">Offline Standalone Report</span>',
            "</header>",
            _render_kpi_strip(kpis),
            _render_repo_table(runs),
            _render_rule_breakdown(rule_rows, total_rule_hits),
            _render_diff_section(runs),
            '<footer class="page-footer">Generated by patchfleet · zero external dependencies</footer>',
            "</main>",
            f"<script>\n{_JS}\n</script>",
            "</body>",
            "</html>",
        ]
    )

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document, encoding="utf-8")

    return document
