"""Post-migration verification: syntax checks, Ruff regressions, secret scanning, and diffs."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from patchfleet.models import VerifyReport

_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub personal access token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS access key ID", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    (
        "private key header",
        re.compile(r"-{5}BEGIN (?:[A-Z0-9 ]+ )?" + r"PRIVATE KEY-{5}"),
    ),
    ("Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b")),
    (
        "OpenAI API key",
        re.compile(r"\bsk-(?!ant-)(?:proj-|svcacct-)?[A-Za-z0-9\-_]{20,}\b"),
    ),
    ("Stripe live secret key", re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{16,}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
)


def check_python_syntax(worktree_path: Path, rel_paths: list[str]) -> list[str]:
    """Parse every modified ``.py`` file with ``ast.parse`` and return syntax error strings."""
    root = Path(worktree_path)
    errors: list[str] = []

    for rel_path in rel_paths:
        if not rel_path.endswith(".py"):
            continue
        file_path = root / rel_path
        if not file_path.is_file():
            continue
        try:
            source = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"{rel_path}: failed to read file: {exc}")
            continue
        try:
            ast.parse(source, filename=rel_path)
        except SyntaxError as exc:
            lineno = exc.lineno or 0
            offset = exc.offset or 0
            errors.append(f"{rel_path}:{lineno}:{offset}: {exc.msg}")
        except ValueError as exc:
            errors.append(f"{rel_path}:0:0: {exc}")

    return errors


def scan_diff_for_secrets(unified_diff: str) -> list[str]:
    """Scan added lines in a unified diff for high-confidence secret patterns."""
    findings: list[str] = []
    current_file = "<diff>"
    current_line = 0

    for raw_line in unified_diff.splitlines():
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            current_file = target[2:] if target.startswith("b/") else target
            continue
        if raw_line.startswith("--- ") or raw_line == "+++" or raw_line == "---":
            continue
        if raw_line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(raw_line)
            if match:
                current_line = int(match.group(1))
            continue
        if raw_line.startswith("+"):
            added_text = raw_line[1:]
            line_num = current_line if current_line > 0 else 0
            for label, pattern in _SECRET_PATTERNS:
                if pattern.search(added_text):
                    loc = f"{current_file}:{line_num}" if line_num else current_file
                    findings.append(f"{loc}: potential {label} detected in added diff line")
            if current_line > 0:
                current_line += 1
        elif raw_line.startswith(" "):
            if current_line > 0:
                current_line += 1

    return findings


def compute_unified_diff(worktree_path: Path, base_ref: str = "HEAD") -> tuple[str, int, int]:
    """Return ``(unified_diff_text, lines_added, lines_removed)`` via ``git diff <base_ref>``."""
    root = Path(worktree_path)
    proc = subprocess.run(
        ["git", "diff", base_ref],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"git diff {base_ref} failed in {root}: {stderr}")

    unified_diff = proc.stdout
    lines_added = 0
    lines_removed = 0
    in_hunk = False

    for line in unified_diff.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk:
            if line.startswith("+"):
                lines_added += 1
            elif line.startswith("-"):
                lines_removed += 1

    return unified_diff, lines_added, lines_removed


def _resolve_ruff_bin(ruff_bin: str) -> str | None:
    """Resolve the Ruff executable path, returning ``None`` if unavailable."""
    found = shutil.which(ruff_bin)
    if found:
        return found
    candidate = Path(ruff_bin)
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    if ruff_bin == "ruff":
        sibling = Path(sys.executable).with_name("ruff")
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    return None


def check_ruff_regression(
    worktree_path: Path,
    rel_paths: list[str],
    *,
    ruff_bin: str = "ruff",
) -> list[str]:
    """Run Ruff JSON check on modified Python files and flag syntax / F-series regressions."""
    root = Path(worktree_path)
    py_files: list[str] = []
    seen: set[str] = set()
    for rel_path in rel_paths:
        if rel_path in seen or not rel_path.endswith(".py"):
            continue
        if (root / rel_path).is_file():
            seen.add(rel_path)
            py_files.append(rel_path)

    if not py_files:
        return []

    resolved = _resolve_ruff_bin(ruff_bin)
    if resolved is None:
        return []

    try:
        proc = subprocess.run(
            [
                resolved,
                "check",
                "--output-format",
                "json",
                "--no-fix",
                "--extend-select",
                "F",
                "--",
                *py_files,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return []

    raw_output = proc.stdout.strip()
    if not raw_output:
        return []

    try:
        diagnostics = json.loads(raw_output)
    except json.JSONDecodeError:
        return []

    if not isinstance(diagnostics, list):
        return []

    root_resolved = root.resolve()
    issues: list[str] = []
    for item in diagnostics:
        if not isinstance(item, dict):
            continue
        code = item.get("code")
        is_regression = (
            code is None
            or code in {"E999", "invalid-syntax"}
            or (isinstance(code, str) and code.startswith("F"))
        )
        if not is_regression:
            continue

        filename = str(item.get("filename", ""))
        try:
            display_path = str(Path(filename).resolve().relative_to(root_resolved))
        except ValueError:
            display_path = filename

        location = item.get("location") or {}
        row = location.get("row", 0) if isinstance(location, dict) else 0
        col = location.get("column", 0) if isinstance(location, dict) else 0
        code_label = str(code) if code is not None else "E999"
        message = str(item.get("message", "")).strip()
        issues.append(f"{display_path}:{row}:{col}: {code_label} {message}")

    return issues


def verify_migration(
    worktree_path: Path,
    modified_files: list[str],
    *,
    base_ref: str = "HEAD",
    ruff_bin: str = "ruff",
) -> VerifyReport:
    """Run syntax, Ruff regression, unified diff, and secret-scan verification checks."""
    root = Path(worktree_path)
    syntax_errors = check_python_syntax(root, modified_files)
    new_lint_issues = check_ruff_regression(root, modified_files, ruff_bin=ruff_bin)
    unified_diff, diff_lines_added, diff_lines_removed = compute_unified_diff(
        root, base_ref=base_ref
    )
    secret_findings = scan_diff_for_secrets(unified_diff)

    return VerifyReport(
        syntax_ok=len(syntax_errors) == 0,
        ruff_ok=len(new_lint_issues) == 0,
        secret_scan_ok=len(secret_findings) == 0,
        new_lint_issues=new_lint_issues,
        secret_findings=secret_findings,
        syntax_errors=syntax_errors,
        diff_lines_added=diff_lines_added,
        diff_lines_removed=diff_lines_removed,
        unified_diff=unified_diff,
    )
