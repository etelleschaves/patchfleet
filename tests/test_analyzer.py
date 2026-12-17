"""Tests for patchfleet.analyzer."""

from __future__ import annotations

from pathlib import Path

from patchfleet.analyzer import (
    build_import_graph,
    discover_python_files,
    scan_repository,
    topological_migration_order,
)
from patchfleet.models import ScanSummary


def _write(base: Path, rel: str, content: str) -> Path:
    path = base / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_discover_python_files_excludes_default_dirs(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    _write(tmp_path, "pkg/core.py", "x = 1\n")
    _write(tmp_path, "pkg/notes.txt", "not python\n")

    for ignored in (
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        ".eggs",
        ".tox",
    ):
        _write(tmp_path, f"{ignored}/skip.py", "x = 0\n")

    found = discover_python_files(tmp_path)
    assert found == ["pkg/__init__.py", "pkg/core.py"]

    custom = discover_python_files(tmp_path, exclude_dirs={"pkg"})
    assert "pkg/core.py" not in custom
    assert "build/skip.py" in custom


def test_build_import_graph_resolves_absolute_relative_src_and_syntax_error(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "src/demo/__init__.py", "from . import leaf\n")
    _write(tmp_path, "src/demo/leaf.py", "import json\nVALUE = 1\n")
    _write(tmp_path, "src/demo/mid.py", "from demo.leaf import VALUE\n")
    _write(
        tmp_path,
        "src/demo/sub/__init__.py",
        "from ..mid import VALUE\n",
    )
    _write(
        tmp_path,
        "src/demo/sub/worker.py",
        "from . import VALUE\nfrom .. import leaf\nimport demo.mid\n",
    )
    _write(tmp_path, "src/demo/broken.py", "def bad(:\n    pass\n")

    py_files = discover_python_files(tmp_path)
    graph = build_import_graph(tmp_path, py_files)

    assert graph["src/demo/leaf.py"] == []
    assert graph["src/demo/__init__.py"] == ["src/demo/leaf.py"]
    assert graph["src/demo/mid.py"] == ["src/demo/leaf.py"]
    assert graph["src/demo/sub/__init__.py"] == ["src/demo/mid.py"]
    assert graph["src/demo/sub/worker.py"] == [
        "src/demo/leaf.py",
        "src/demo/mid.py",
        "src/demo/sub/__init__.py",
    ]
    assert graph["src/demo/broken.py"] == []


def test_multi_module_chain_diamond_and_cycle_topological_order(tmp_path: Path) -> None:
    """Verify leaf-first ordering across linear chain + diamond + cycle."""
    _write(tmp_path, "pkg/__init__.py", "")

    # Linear chain: chain_leaf <- chain_mid <- chain_top
    _write(tmp_path, "pkg/chain_leaf.py", "A = 1\n")
    _write(tmp_path, "pkg/chain_mid.py", "from .chain_leaf import A\nB = A + 1\n")
    _write(tmp_path, "pkg/chain_top.py", "from pkg.chain_mid import B\nC = B + 1\n")

    # Diamond: d_base <- (d_left, d_right) <- d_join
    _write(tmp_path, "pkg/d_base.py", "BASE = 10\n")
    _write(tmp_path, "pkg/d_left.py", "from .d_base import BASE\nLEFT = BASE + 1\n")
    _write(tmp_path, "pkg/d_right.py", "from pkg import d_base\nRIGHT = d_base.BASE + 2\n")
    _write(
        tmp_path,
        "pkg/d_join.py",
        "from .d_left import LEFT\nfrom .d_right import RIGHT\nTOTAL = LEFT + RIGHT\n",
    )

    # Cycle: cyc_b <-> cyc_a (both also depend on d_base), plus downstream app_entry
    _write(
        tmp_path,
        "pkg/cyc_a.py",
        "from .d_base import BASE\nfrom . import cyc_b\n",
    )
    _write(
        tmp_path,
        "pkg/cyc_b.py",
        "from . import cyc_a\n",
    )
    _write(
        tmp_path,
        "pkg/app_entry.py",
        "from .cyc_a import BASE\nfrom .chain_top import C\nfrom .d_join import TOTAL\n",
    )

    summary = scan_repository(tmp_path)
    assert isinstance(summary, ScanSummary)
    assert summary.cycles_broken >= 1
    assert summary.cycles_broken == 1

    order = summary.topological_order
    assert set(order) == set(summary.python_files)
    assert len(order) == len(summary.python_files)

    idx = {path: i for i, path in enumerate(order)}

    # Linear chain must be leaf-first
    assert idx["pkg/chain_leaf.py"] < idx["pkg/chain_mid.py"] < idx["pkg/chain_top.py"]

    # Diamond must be leaf-first with deterministic alphabetical tie-breaking
    assert idx["pkg/d_base.py"] < idx["pkg/d_left.py"] < idx["pkg/d_join.py"]
    assert idx["pkg/d_base.py"] < idx["pkg/d_right.py"] < idx["pkg/d_join.py"]
    assert idx["pkg/d_left.py"] < idx["pkg/d_right.py"]

    # Cycle depends on d_base, breaks alphabetically (cyc_a before cyc_b),
    # and downstream app_entry comes after its dependencies (including cyc_a, chain_top, d_join).
    assert idx["pkg/d_base.py"] < idx["pkg/cyc_a.py"]
    assert idx["pkg/cyc_a.py"] < idx["pkg/cyc_b.py"]
    assert idx["pkg/cyc_a.py"] < idx["pkg/app_entry.py"]
    assert idx["pkg/chain_top.py"] < idx["pkg/app_entry.py"]
    assert idx["pkg/d_join.py"] < idx["pkg/app_entry.py"]


def test_topological_order_pure_dag_has_zero_cycles() -> None:
    files = ["a.py", "b.py", "c.py"]
    edges = {
        "a.py": ["b.py"],
        "b.py": ["c.py"],
        "c.py": [],
    }
    order, cycles_broken = topological_migration_order(files, edges)
    assert order == ["c.py", "b.py", "a.py"]
    assert cycles_broken == 0


def test_scan_repository_hotspot_accuracy(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pkg/v1_models.py",
        '''"""Pydantic v1 model with every hotspot."""
from pydantic import BaseModel, BaseSettings, root_validator, validator


class Settings(BaseSettings):
    debug: bool = False


class User(BaseModel):
    name: str

    class Config:
        orm_mode = True

    @validator("name")
    def validate_name(cls, v: str) -> str:
        return v.strip()

    @root_validator(pre=True)
    def validate_root(cls, values: dict) -> dict:
        return values


def helpers(u: User, raw: str, payload: dict) -> None:
    _ = u.dict()
    _ = u.json(indent=2)
    _ = User.parse_obj(payload)
    _ = User.parse_raw(raw)
''',
    )

    _write(
        tmp_path,
        "pkg/legacy_types.py",
        """from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple, Union

def build() -> Tuple[List[int], Dict[str, Set[str]], Optional[Union[int, str]]]:
    _ = datetime.utcnow()
    return ([], {}, None)
""",
    )

    _write(
        tmp_path,
        "pkg/legacy_qualified.py",
        """import datetime as dt
import typing as t

def f(x: t.Optional[t.List[str]], y: t.Dict[str, t.Union[int, str]]) -> t.Tuple[t.Set[int], dt.datetime]:
    return (set(), dt.datetime.utcnow())
""",
    )

    _write(
        tmp_path,
        "pkg/clean_v2.py",
        '''"""Migrated module: no longer uses @validator, .dict(), orm_mode, typing.List, or datetime.utcnow."""
from datetime import UTC, datetime
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic_settings import BaseSettings


class AppSettings(BaseSettings):
    env: str = "prod"


class CleanUser(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    tags: list[str]
    meta: dict[str, int | None]

    @field_validator("tags")
    @classmethod
    def check_tags(cls, v: list[str]) -> list[str]:
        return v


def now() -> datetime:
    return datetime.now(UTC)
''',
    )

    _write(
        tmp_path,
        "pkg/syntax_err_hotspots.py",
        """from typing import List
def broken(:
    x.parse_obj({})
    datetime.utcnow()
""",
    )

    summary = scan_repository(tmp_path)

    expected_pydantic = sorted(
        [
            "@validator",
            "@root_validator",
            ".dict()",
            ".json()",
            ".parse_obj(",
            ".parse_raw(",
            "orm_mode",
            "class Config",
            "BaseSettings",
        ]
    )
    assert summary.pydantic_v1_hits["pkg/v1_models.py"] == expected_pydantic
    assert "pkg/clean_v2.py" not in summary.pydantic_v1_hits
    assert "pkg/legacy_types.py" not in summary.pydantic_v1_hits

    expected_typing = sorted(
        [
            "typing.List",
            "typing.Dict",
            "typing.Set",
            "typing.Tuple",
            "typing.Optional",
            "typing.Union",
            "datetime.utcnow",
        ]
    )
    assert summary.legacy_typing_hits["pkg/legacy_types.py"] == expected_typing
    assert summary.legacy_typing_hits["pkg/legacy_qualified.py"] == expected_typing
    assert "pkg/clean_v2.py" not in summary.legacy_typing_hits

    # SyntaxError fallback should still catch hotspots without failing the scan
    assert ".parse_obj(" in summary.pydantic_v1_hits["pkg/syntax_err_hotspots.py"]
    assert "typing.List" in summary.legacy_typing_hits["pkg/syntax_err_hotspots.py"]
    assert "datetime.utcnow" in summary.legacy_typing_hits["pkg/syntax_err_hotspots.py"]
