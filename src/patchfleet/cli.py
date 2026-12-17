"""Command-line interface for patchfleet."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from patchfleet import __version__
from patchfleet.analyzer import scan_repository
from patchfleet.engine import migrate_batch, migrate_repository
from patchfleet.governor import StopcastGovernor
from patchfleet.ledger import MigrationLedger
from patchfleet.models import RepoSpec
from patchfleet.report import render_html_report

app = typer.Typer(
    name="patchfleet",
    help="Parallel multi-repo Python code-migration swarm governed by stopcast.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def scan(
    repo: Path = typer.Argument(..., help="Local Python repository path to scan."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON summary."),
) -> None:
    """Build intra-repo import DAG and report Pydantic v1 & legacy typing hotspots."""
    summary = scan_repository(repo.resolve())
    if as_json:
        payload = {
            "repo_root": summary.repo_root,
            "python_files": len(summary.python_files),
            "cycles_broken": summary.cycles_broken,
            "pydantic_v1_files": len(summary.pydantic_v1_hits),
            "legacy_typing_files": len(summary.legacy_typing_hits),
            "pydantic_v1_hits": summary.pydantic_v1_hits,
            "legacy_typing_hits": summary.legacy_typing_hits,
        }
        console.print_json(json.dumps(payload))
        return

    table = Table(title=f"patchfleet scan: {repo.name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    table.add_row("Python files", str(len(summary.python_files)))
    table.add_row("Import cycles broken", str(summary.cycles_broken))
    table.add_row("Files with Pydantic v1 hits", str(len(summary.pydantic_v1_hits)))
    table.add_row("Files with legacy typing hits", str(len(summary.legacy_typing_hits)))
    console.print(table)


@app.command()
def migrate(
    repo: str = typer.Argument(..., help="Local Git repo path or remote Git URL."),
    name: str | None = typer.Option(None, "--name", help="Display name for this repo."),
    ref: str = typer.Option("HEAD", "--ref", help="Git ref/branch/commit to migrate from."),
    pack: str = typer.Option(
        "all", "--pack", help="Codemod pack: all, pydantic_v2, modern_typing."
    ),
    test_cmd: str = typer.Option("pytest -q", "--test-cmd", help="Test command inside worktree."),
    ledger_db: Path = typer.Option(
        Path("patchfleet.duckdb"), "--ledger", help="DuckDB ledger path."
    ),
    html_report: Path | None = typer.Option(
        None, "--report", help="Optional HTML report output path."
    ),
    alpha: float = typer.Option(
        0.05, "--alpha", help="stopcast conformal false-abort target alpha."
    ),
    max_repairs: int = typer.Option(5, "--max-repairs", help="Maximum repair attempts."),
    repair_cmd: str | None = typer.Option(
        None, "--repair-cmd", help="Optional external LLM/CLI repair command."
    ),
    bisect: bool = typer.Option(
        True, "--bisect/--no-bisect", help="Run O(log F) git bisect on breaking files."
    ),
    skip_baseline: bool = typer.Option(False, "--skip-baseline", help="Skip baseline test check."),
) -> None:
    """Migrate a single Git repository inside an isolated worktree."""
    repo_name = name or Path(repo.rstrip("/")).stem
    spec = RepoSpec(
        name=repo_name,
        path_or_url=repo,
        ref=ref,
        test_cmd=shlex.split(test_cmd),
    )
    with MigrationLedger(ledger_db) as ledger:
        rec = migrate_repository(
            spec,
            pack=pack,
            ledger=ledger,
            governor=StopcastGovernor(alpha=alpha),
            max_repair_attempts=max_repairs,
            external_repair_cmd=repair_cmd,
            run_bisect=bisect,
            skip_baseline_tests=skip_baseline,
        )
        if html_report is not None:
            render_html_report([rec], summary=ledger.summary_metrics(), out_path=html_report)

    console.print(
        f"[bold]{rec.repo_name}[/bold] -> [cyan]{rec.status}[/cyan] "
        f"(files={rec.files_changed}/{rec.files_scanned}, rules={rec.rules_applied}, "
        f"+{rec.diff_lines_added}/-{rec.diff_lines_removed}, {rec.duration_sec:.2f}s)  {rec.notes}"
    )


@app.command()
def batch(
    manifest: Path = typer.Argument(..., help="JSON manifest listing target repositories."),
    pack: str = typer.Option(
        "all", "--pack", help="Codemod pack: all, pydantic_v2, modern_typing."
    ),
    workers: int = typer.Option(4, "--workers", help="Parallel repository workers."),
    ledger_db: Path = typer.Option(
        Path("patchfleet.duckdb"), "--ledger", help="DuckDB ledger path."
    ),
    html_report: Path = typer.Option(
        Path("artifacts/migration_report.html"), "--report", help="HTML report path."
    ),
    json_out: Path | None = typer.Option(
        None, "--json-out", help="Optional JSON ledger summary path."
    ),
    alpha: float = typer.Option(
        0.05, "--alpha", help="stopcast conformal false-abort target alpha."
    ),
    bisect: bool = typer.Option(
        True, "--bisect/--no-bisect", help="Run git bisect on breaking files."
    ),
    skip_baseline: bool = typer.Option(False, "--skip-baseline", help="Skip baseline test check."),
) -> None:
    """Run parallel migrations across a manifest of Git repositories."""
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    items = raw["repos"] if isinstance(raw, dict) and "repos" in raw else raw
    specs = [
        RepoSpec(
            name=item["name"],
            path_or_url=item["path_or_url"],
            ref=item.get("ref", "HEAD"),
            test_cmd=item.get("test_cmd", ["pytest", "-q"]),
            timeout_sec=int(item.get("timeout_sec", 180)),
        )
        for item in items
    ]
    with MigrationLedger(ledger_db) as ledger:
        runs = migrate_batch(
            specs,
            pack=pack,
            ledger=ledger,
            alpha=alpha,
            max_workers=workers,
            run_bisect=bisect,
            skip_baseline_tests=skip_baseline,
        )
        summary = ledger.summary_metrics()
        render_html_report(runs, summary=summary, out_path=html_report)
        if json_out is not None:
            ledger.export_json(json_out)

    table = Table(title=f"patchfleet batch ({len(runs)} repos, pack={pack})")
    table.add_column("Repo", style="bold")
    table.add_column("Status")
    table.add_column("Files", justify="right")
    table.add_column("Rules", justify="right")
    table.add_column("Diff", justify="right")
    table.add_column("Culprit")
    table.add_column("Sec", justify="right")
    for r in runs:
        table.add_row(
            r.repo_name,
            r.status,
            f"{r.files_changed}/{r.files_scanned}",
            str(r.rules_applied),
            f"+{r.diff_lines_added}/-{r.diff_lines_removed}",
            r.bisected_culprit or "-",
            f"{r.duration_sec:.1f}s",
        )
    console.print(table)
    console.print(f"[green]HTML report -> {html_report}  |  Ledger -> {ledger_db}[/green]")


@app.command("ledger")
def show_ledger(
    ledger_db: Path = typer.Argument(Path("patchfleet.duckdb"), help="DuckDB ledger path."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON summary."),
) -> None:
    """Display ROI and telemetry summary from a DuckDB migration ledger."""
    with MigrationLedger(ledger_db) as db:
        summary = db.summary_metrics()
    if as_json:
        console.print_json(json.dumps(summary, default=str))
        return
    table = Table(title=f"patchfleet ledger ({ledger_db})")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for k in (
        "total_runs",
        "passed_runs",
        "pass_rate",
        "total_files_changed",
        "total_rules_applied",
        "total_tokens_used",
        "total_tokens_saved",
        "median_duration_sec",
    ):
        if k in summary:
            table.add_row(k, str(summary[k]))
    console.print(table)


@app.command()
def version() -> None:
    """Print installed patchfleet version."""
    typer.echo(f"patchfleet {__version__}")
