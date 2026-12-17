"""Static repository analyzer: Python discovery, import graph, topological order, and hotspot scan."""

from __future__ import annotations

import ast
import heapq
import os
import re
from pathlib import Path, PurePosixPath

from patchfleet.models import ScanSummary

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        ".eggs",
        ".tox",
    }
)

_LEGACY_TYPING_SYMBOLS: frozenset[str] = frozenset(
    {"List", "Dict", "Set", "Tuple", "Optional", "Union"}
)

_PYDANTIC_V1_CALL_ATTRS: dict[str, str] = {
    "dict": ".dict()",
    "json": ".json()",
    "parse_obj": ".parse_obj(",
    "parse_raw": ".parse_raw(",
}

_PYDANTIC_V1_DECORATORS: dict[str, str] = {
    "validator": "@validator",
    "root_validator": "@root_validator",
}

_PYDANTIC_V1_FALLBACK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("@validator", re.compile(r"@(?:[\w.]+\.)?validator\b")),
    ("@root_validator", re.compile(r"@(?:[\w.]+\.)?root_validator\b")),
    (".dict()", re.compile(r"\.dict\s*\(")),
    (".json()", re.compile(r"\.json\s*\(")),
    (".parse_obj(", re.compile(r"\.parse_obj\s*\(")),
    (".parse_raw(", re.compile(r"\.parse_raw\s*\(")),
    ("orm_mode", re.compile(r"\borm_mode\b")),
    ("class Config", re.compile(r"\bclass\s+Config\b")),
    ("BaseSettings", re.compile(r"\bBaseSettings\b")),
)

_FROM_TYPING_RE = re.compile(r"\bfrom\s+typing\s+import\s+\(?([^)\n]+)\)?")
_DATETIME_UTCNOW_RE = re.compile(r"\bdatetime\.utcnow\b")


def discover_python_files(
    repo_root: Path,
    *,
    exclude_dirs: set[str] | None = None,
) -> list[str]:
    """Discover all Python files under ``repo_root`` as sorted relative POSIX paths."""
    root = Path(repo_root).resolve()
    excluded = DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs
    py_files: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            rel = (current_dir / filename).relative_to(root).as_posix()
            py_files.append(rel)

    py_files.sort()
    return py_files


def _build_module_index(py_files: list[str]) -> dict[str, str]:
    """Map dotted Python module names to relative POSIX file paths."""
    index: dict[str, str] = {}

    for rel_path in py_files:
        p = PurePosixPath(rel_path)
        parts = p.parts[:-1] if p.name == "__init__.py" else (*p.parts[:-1], p.stem)
        if parts:
            index[".".join(parts)] = rel_path

    # Also support standard src/ layout imports (e.g. src/pkg/mod.py -> pkg.mod).
    for rel_path in py_files:
        p = PurePosixPath(rel_path)
        parts = p.parts[:-1] if p.name == "__init__.py" else (*p.parts[:-1], p.stem)
        if len(parts) >= 2 and parts[0] == "src":
            index.setdefault(".".join(parts[1:]), rel_path)

    return index


def _resolve_relative_parts(parts: tuple[str, ...], py_file_set: set[str]) -> str | None:
    """Resolve a tuple of POSIX path segments to a module or package file in ``py_file_set``."""
    if not parts:
        return None
    module_candidate = "/".join((*parts[:-1], f"{parts[-1]}.py"))
    if module_candidate in py_file_set:
        return module_candidate
    package_candidate = "/".join((*parts, "__init__.py"))
    if package_candidate in py_file_set:
        return package_candidate
    return None


def _resolve_absolute_name(name: str, module_index: dict[str, str]) -> str | None:
    """Resolve a dotted absolute import name to an intra-repo file path, if present."""
    if name in module_index:
        return module_index[name]
    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        prefix = ".".join(parts[:i])
        if prefix in module_index:
            return module_index[prefix]
    return None


def _read_source(path: Path) -> str | None:
    """Read a Python source file as UTF-8, returning None on I/O errors."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def build_import_graph(repo_root: Path, py_files: list[str]) -> dict[str, list[str]]:
    """Build an intra-repo dependency graph mapping each file to the repo files it imports.

    Tolerates files with syntax or read errors (recording an empty dependency list for them).
    """
    root = Path(repo_root).resolve()
    unique_files = sorted(set(py_files))
    py_file_set = set(unique_files)
    module_index = _build_module_index(unique_files)
    edges: dict[str, list[str]] = {}

    for rel_path in unique_files:
        source = _read_source(root / rel_path)
        if source is None:
            edges[rel_path] = []
            continue

        try:
            tree = ast.parse(source, filename=rel_path)
        except (SyntaxError, ValueError):
            edges[rel_path] = []
            continue

        deps: set[str] = set()
        pkg_parts = PurePosixPath(rel_path).parts[:-1]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = _resolve_absolute_name(alias.name, module_index)
                    if target and target != rel_path:
                        deps.add(target)

            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    up = node.level - 1
                    if up > len(pkg_parts):
                        continue
                    base_parts = pkg_parts[: len(pkg_parts) - up]
                    mod_parts = (
                        base_parts + tuple(node.module.split(".")) if node.module else base_parts
                    )
                    for alias in node.names:
                        resolved: str | None = None
                        if alias.name != "*":
                            resolved = _resolve_relative_parts(
                                (*mod_parts, alias.name), py_file_set
                            )
                        if resolved is None:
                            resolved = _resolve_relative_parts(mod_parts, py_file_set)
                        if resolved and resolved != rel_path:
                            deps.add(resolved)
                elif node.module:
                    for alias in node.names:
                        resolved = None
                        if alias.name != "*":
                            candidate = f"{node.module}.{alias.name}"
                            resolved = module_index.get(candidate)
                        if resolved is None:
                            resolved = _resolve_absolute_name(node.module, module_index)
                        if resolved and resolved != rel_path:
                            deps.add(resolved)

        edges[rel_path] = sorted(deps)

    return edges


def _source_scc_nodes(
    remaining: set[str],
    deps_map: dict[str, set[str]],
) -> set[str]:
    """Return nodes in SCCs that have no remaining dependencies outside their own SCC."""
    index_counter = 0
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[set[str]] = []

    for start in sorted(remaining):
        if start in index:
            continue
        index[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        call_stack: list[tuple[str, list[str], int]] = [
            (start, sorted(deps_map[start] & remaining), 0)
        ]

        while call_stack:
            node, nbrs, pos = call_stack[-1]
            if pos < len(nbrs):
                call_stack[-1] = (node, nbrs, pos + 1)
                nxt = nbrs[pos]
                if nxt not in index:
                    index[nxt] = lowlink[nxt] = index_counter
                    index_counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, sorted(deps_map[nxt] & remaining), 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index[nxt])
            else:
                call_stack.pop()
                if lowlink[node] == index[node]:
                    scc: set[str] = set()
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        scc.add(member)
                        if member == node:
                            break
                    sccs.append(scc)
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])

    result: set[str] = set()
    for scc in sccs:
        has_external_dep = any(bool((deps_map[n] & remaining) - scc) for n in scc)
        if not has_external_dep:
            result.update(scc)
    return result


def topological_migration_order(
    py_files: list[str],
    import_edges: dict[str, list[str]],
) -> tuple[list[str], int]:
    """Compute leaf-first migration order using Kahn's algorithm.

    Modules with zero intra-repo dependencies come first. Any remaining import cycles
    are broken deterministically by selecting the alphabetically first module in a
    source strongly connected component.

    Returns ``(ordered_files, cycles_broken)``.
    """
    nodes = sorted(set(py_files))
    node_set = set(nodes)

    deps_map: dict[str, set[str]] = {}
    dependents: dict[str, list[str]] = {n: [] for n in nodes}
    in_degree: dict[str, int] = {}

    for node in nodes:
        deps = {d for d in import_edges.get(node, ()) if d in node_set and d != node}
        deps_map[node] = deps
        in_degree[node] = len(deps)
        for dep in deps:
            dependents[dep].append(node)

    ready: list[str] = [n for n in nodes if in_degree[n] == 0]
    heapq.heapify(ready)

    ordered: list[str] = []
    remaining: set[str] = set(nodes)
    cycles_broken = 0

    def _emit(current: str) -> None:
        remaining.remove(current)
        ordered.append(current)
        for dep_consumer in dependents[current]:
            if dep_consumer in remaining:
                in_degree[dep_consumer] -= 1
                if in_degree[dep_consumer] == 0:
                    heapq.heappush(ready, dep_consumer)

    while remaining:
        while ready:
            current = heapq.heappop(ready)
            if current in remaining:
                _emit(current)

        if remaining:
            candidates = _source_scc_nodes(remaining, deps_map)
            chosen = min(candidates) if candidates else min(remaining)
            cycles_broken += 1
            _emit(chosen)

    return ordered, cycles_broken


def _decorator_name(decorator: ast.expr) -> str | None:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return None


def _scan_hotspots_regex(source: str) -> tuple[list[str], list[str]]:
    """Regex fallback hotspot scanner for files that fail AST parsing."""
    pydantic_hits: set[str] = set()
    typing_hits: set[str] = set()

    for label, pattern in _PYDANTIC_V1_FALLBACK_PATTERNS:
        if pattern.search(source):
            pydantic_hits.add(label)

    for sym in _LEGACY_TYPING_SYMBOLS:
        if re.search(rf"\btyping\.{sym}\b", source):
            typing_hits.add(f"typing.{sym}")

    for match in _FROM_TYPING_RE.finditer(source):
        imported_block = match.group(1)
        for sym in _LEGACY_TYPING_SYMBOLS:
            if re.search(rf"\b{sym}\b", imported_block):
                typing_hits.add(f"typing.{sym}")

    if _DATETIME_UTCNOW_RE.search(source):
        typing_hits.add("datetime.utcnow")

    return sorted(pydantic_hits), sorted(typing_hits)


def _scan_hotspots(source: str, filename: str) -> tuple[list[str], list[str]]:
    """Scan a Python source file for Pydantic v1 and legacy typing hotspots."""
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError):
        return _scan_hotspots_regex(source)

    pydantic_hits: set[str] = set()
    typing_hits: set[str] = set()

    typing_aliases: set[str] = {"typing"}
    datetime_aliases: set[str] = {"datetime"}
    imported_pydantic_settings_v2 = False
    imported_pydantic_v1_settings = False
    referenced_base_settings = False

    nodes = list(ast.walk(tree))

    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "typing" and alias.asname:
                    typing_aliases.add(alias.asname)
                elif alias.name == "datetime" and alias.asname:
                    datetime_aliases.add(alias.asname)

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "typing":
                for alias in node.names:
                    if alias.name in _LEGACY_TYPING_SYMBOLS:
                        typing_hits.add(f"typing.{alias.name}")
            elif mod == "datetime":
                for alias in node.names:
                    if alias.name == "datetime":
                        datetime_aliases.add(alias.asname or "datetime")
            elif mod == "pydantic_settings":
                for alias in node.names:
                    if alias.name == "BaseSettings":
                        imported_pydantic_settings_v2 = True
            elif mod == "pydantic" or mod.startswith("pydantic."):
                for alias in node.names:
                    if alias.name == "BaseSettings":
                        imported_pydantic_v1_settings = True
                        pydantic_hits.add("BaseSettings")

    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                name = _decorator_name(dec)
                if name in _PYDANTIC_V1_DECORATORS:
                    pydantic_hits.add(_PYDANTIC_V1_DECORATORS[name])

        elif isinstance(node, ast.ClassDef):
            if node.name == "Config":
                pydantic_hits.add("class Config")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                label = _PYDANTIC_V1_CALL_ATTRS.get(node.func.attr)
                if label is not None:
                    pydantic_hits.add(label)
            for kw in node.keywords:
                if kw.arg == "orm_mode":
                    pydantic_hits.add("orm_mode")

        elif isinstance(node, ast.Attribute):
            if node.attr == "orm_mode":
                pydantic_hits.add("orm_mode")
            elif node.attr == "BaseSettings":
                referenced_base_settings = True
            elif node.attr == "utcnow":
                val = node.value
                if (isinstance(val, ast.Name) and val.id in datetime_aliases) or (
                    isinstance(val, ast.Attribute) and val.attr == "datetime"
                ):
                    typing_hits.add("datetime.utcnow")
            elif (
                node.attr in _LEGACY_TYPING_SYMBOLS
                and isinstance(node.value, ast.Name)
                and node.value.id in typing_aliases
            ):
                typing_hits.add(f"typing.{node.attr}")

        elif isinstance(node, ast.Name):
            if node.id == "orm_mode":
                pydantic_hits.add("orm_mode")
            elif node.id == "BaseSettings":
                referenced_base_settings = True

    if referenced_base_settings and (
        imported_pydantic_v1_settings or not imported_pydantic_settings_v2
    ):
        pydantic_hits.add("BaseSettings")

    return sorted(pydantic_hits), sorted(typing_hits)


def scan_repository(repo_root: Path) -> ScanSummary:
    """Scan a repository to build its import graph, migration order, and hotspot inventory."""
    root = Path(repo_root).resolve()
    py_files = discover_python_files(root)
    import_edges = build_import_graph(root, py_files)
    topo_order, cycles_broken = topological_migration_order(py_files, import_edges)

    pydantic_v1_hits: dict[str, list[str]] = {}
    legacy_typing_hits: dict[str, list[str]] = {}

    for rel_path in py_files:
        source = _read_source(root / rel_path)
        if source is None:
            continue
        p_hits, t_hits = _scan_hotspots(source, rel_path)
        if p_hits:
            pydantic_v1_hits[rel_path] = p_hits
        if t_hits:
            legacy_typing_hits[rel_path] = t_hits

    return ScanSummary(
        repo_root=str(root),
        python_files=py_files,
        topological_order=topo_order,
        import_edges=import_edges,
        pydantic_v1_hits=pydantic_v1_hits,
        legacy_typing_hits=legacy_typing_hits,
        cycles_broken=cycles_broken,
    )
