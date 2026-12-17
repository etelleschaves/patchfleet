"""End-to-end integration tests for patchfleet engine, batch orchestration, bisect, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchfleet.cli import app
from patchfleet.engine import migrate_batch, migrate_repository
from patchfleet.ledger import MigrationLedger
from patchfleet.models import RepoSpec
from patchfleet.report import render_html_report


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)


def _init_repo(repo: Path, files: dict[str, str]) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


def test_e2e_clean_migration_pass_and_ledger_report(tmp_path: Path) -> None:
    repo = _init_repo(
        tmp_path / "clean_repo",
        {
            "pkg/__init__.py": "",
            "pkg/schemas.py": (
                "from typing import Dict, List, Optional\n"
                "from pydantic import BaseModel\n\n"
                "class Item(BaseModel):\n"
                "    name: str\n"
                "    tags: List[str]\n"
                "    meta: Optional[Dict[str, str]] = None\n\n"
                "def dump_item(item: Item) -> Dict[str, object]:\n"
                "    return item.dict()\n"
            ),
            "tests/test_schemas.py": (
                "from pkg.schemas import Item, dump_item\n\n"
                "def test_roundtrip():\n"
                "    it = Item(name='widget', tags=['a', 'b'])\n"
                "    d = dump_item(it)\n"
                "    assert d['name'] == 'widget'\n"
                "    assert d['tags'] == ['a', 'b']\n"
            ),
        },
    )
    spec = RepoSpec(name="clean_repo", path_or_url=str(repo), test_cmd=["pytest", "-q"])
    db_path = tmp_path / "fleet.duckdb"
    with MigrationLedger(db_path) as ledger:
        rec = migrate_repository(
            spec,
            pack="all",
            worktrees_dir=tmp_path / "wts",
            ledger=ledger,
        )
        summary = ledger.summary_metrics()

    assert rec.status == "clean_pass"
    assert rec.final_tests_ok is True
    assert rec.files_changed == 1
    assert rec.rules_applied >= 3
    assert rec.verify_ok is True
    assert "model_dump" in rec.unified_diff
    assert summary["total_runs"] == 1
    assert summary["clean_pass"] == 1

    html_path = tmp_path / "report.html"
    html = render_html_report([rec], summary=summary, out_path=html_path)
    assert html_path.exists()
    assert "clean_repo" in html
    assert "clean_pass" in html


def test_e2e_batch_and_cli_scan(tmp_path: Path) -> None:
    r1 = _init_repo(
        tmp_path / "repo_one",
        {
            "mod.py": (
                "from typing import List, Optional\n\n"
                "def head(xs: List[int]) -> Optional[int]:\n"
                "    return xs[0] if xs else None\n"
            ),
            "test_mod.py": "from mod import head\ndef test_head():\n    assert head([3, 4]) == 3\n",
        },
    )
    r2 = _init_repo(
        tmp_path / "repo_two",
        {
            "ok.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "test_ok.py": "from ok import add\ndef test_add():\n    assert add(1, 2) == 3\n",
        },
    )
    specs = [
        RepoSpec(name="repo_one", path_or_url=str(r1)),
        RepoSpec(name="repo_two", path_or_url=str(r2)),
    ]
    db_path = tmp_path / "batch.duckdb"
    with MigrationLedger(db_path) as ledger:
        runs = migrate_batch(
            specs,
            pack="modern_typing",
            worktrees_dir=tmp_path / "wts",
            ledger=ledger,
            max_workers=2,
        )

    statuses = {r.repo_name: r.status for r in runs}
    assert statuses["repo_one"] == "clean_pass"
    assert statuses["repo_two"] == "no_changes"

    runner = CliRunner()
    res = runner.invoke(app, ["scan", str(r1), "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["legacy_typing_files"] == 1
