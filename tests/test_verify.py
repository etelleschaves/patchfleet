"""Tests for post-migration verification checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

from patchfleet.verify import (
    check_python_syntax,
    check_ruff_regression,
    compute_unified_diff,
    scan_diff_for_secrets,
    verify_migration,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel_path, content in files.items():
        target = repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    return repo


def test_clean_migration_passes_verify(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path,
        {
            "pkg/app.py": (
                "from typing import List\n\n"
                "def greet(names: List[str]) -> str:\n"
                "    return ', '.join(names)\n"
            ),
        },
    )

    (repo / "pkg/app.py").write_text(
        "def greet(names: list[str]) -> str:\n    return ', '.join(names)\n",
        encoding="utf-8",
    )

    report = verify_migration(repo, ["pkg/app.py"])

    assert report.ok is True
    assert report.syntax_ok is True
    assert report.ruff_ok is True
    assert report.secret_scan_ok is True
    assert report.syntax_errors == []
    assert report.new_lint_issues == []
    assert report.secret_findings == []
    assert report.diff_lines_added == 1
    assert report.diff_lines_removed == 3
    assert "def greet(names: list[str]) -> str:" in report.unified_diff


def test_syntax_error_is_caught(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path,
        {
            "broken.py": "def ok() -> int:\n    return 1\n",
            "README.md": "# Title\n",
        },
    )

    (repo / "broken.py").write_text("def broken( -> int:\n    return 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Updated {{{ not python\n", encoding="utf-8")

    direct_errors = check_python_syntax(repo, ["broken.py", "README.md", "deleted.py"])
    assert len(direct_errors) == 1
    assert "broken.py" in direct_errors[0]

    report = verify_migration(repo, ["broken.py", "README.md"])
    assert report.syntax_ok is False
    assert report.ok is False
    assert any("broken.py" in err for err in report.syntax_errors)


def test_scan_diff_for_secrets_catches_high_confidence_patterns() -> None:
    gh_classic = "ghp" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    gh_fine = "github_" + "pat_" + "11ABCDEFG0123456789_abcdef1234567890"
    aws_key = "AKIA" + "IOSFODNN7EXAMPLE"
    gcp_key = "AIza" + "SyDummyKeyValue1234567890abcdefg"
    priv_hdr = "-----" + "BEGIN " + "PRIVATE KEY" + "-----"
    anthropic_key = "sk-" + "ant-" + "api03-DummyAnthropicKey1234567890"
    openai_key = "sk-" + "proj-" + "DummyOpenAIKeyValue1234567890"

    diff = "\n".join(
        [
            "diff --git a/config.py b/config.py",
            "--- a/config.py",
            "+++ b/config.py",
            "@@ -1,2 +1,9 @@",
            f"-OLD_TOKEN = '{gh_classic}'",
            f" EXISTING_KEY = '{aws_key}'",
            f"+GH = '{gh_classic}'",
            f"+GH_FG = '{gh_fine}'",
            f"+AWS = '{aws_key}'",
            f"+GCP = '{gcp_key}'",
            f"+PEM = '{priv_hdr}'",
            f"+ANTH = '{anthropic_key}'",
            f"+OAI = '{openai_key}'",
        ]
    )

    findings = scan_diff_for_secrets(diff)
    assert len(findings) == 7
    joined = "\n".join(findings)
    assert "GitHub personal access token" in joined
    assert "GitHub fine-grained PAT" in joined
    assert "AWS access key ID" in joined
    assert "Google API key" in joined
    assert "private key header" in joined
    assert "Anthropic API key" in joined
    assert "OpenAI API key" in joined
    assert all("config.py:" in finding for finding in findings)


def test_secret_in_real_repo_fails_verify_migration(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path, {"settings.py": "DEBUG = False\n"})
    fake_token = "ghp" + "_" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6L5k4J3i2"
    (repo / "settings.py").write_text(
        f"DEBUG = False\nTOKEN = '{fake_token}'\n",
        encoding="utf-8",
    )

    report = verify_migration(repo, ["settings.py"])
    assert report.syntax_ok is True
    assert report.ruff_ok is True
    assert report.secret_scan_ok is False
    assert report.ok is False
    assert len(report.secret_findings) == 1
    assert "settings.py:2" in report.secret_findings[0]


def test_compute_unified_diff_counts_lines_across_commits_and_files(tmp_path: Path) -> None:
    repo = _init_git_repo(
        tmp_path,
        {
            "a.py": "x = 1\ny = 2\nz = 3\n",
            "b.py": "alpha = 'a'\nbeta = 'b'\n",
        },
    )
    base_sha = _git(repo, "rev-parse", "HEAD")

    # Modify a.py: remove 1 line (y = 2), add 2 lines
    (repo / "a.py").write_text("x = 1\ny = 20\nw = 40\nz = 3\n", encoding="utf-8")
    # Modify b.py: remove 2 lines, add 1 line
    (repo / "b.py").write_text("gamma = 'g'\n", encoding="utf-8")

    diff_text, added, removed = compute_unified_diff(repo, base_ref="HEAD")
    assert added == 3
    assert removed == 3
    assert "diff --git a/a.py b/a.py" in diff_text
    assert "diff --git a/b.py b/b.py" in diff_text

    # Commit and verify comparing against explicit base_ref still sees full diff
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "migrate files")
    diff_from_base, added_base, removed_base = compute_unified_diff(repo, base_ref=base_sha)
    assert added_base == 3
    assert removed_base == 3
    assert "+gamma = 'g'" in diff_from_base


def test_ruff_regression_flags_f_errors_and_handles_missing_binary(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path, {"mod.py": "def fn() -> int:\n    return 1\n"})
    (repo / "mod.py").write_text(
        "import os\n\n\ndef fn() -> int:\n    return missing_var\n",
        encoding="utf-8",
    )

    issues = check_ruff_regression(repo, ["mod.py"])
    assert any("F401" in issue for issue in issues)
    assert any("F821" in issue for issue in issues)

    # Missing ruff binary returns empty list gracefully
    missing_issues = check_ruff_regression(
        repo,
        ["mod.py"],
        ruff_bin="definitely-nonexistent-ruff-binary-99999",
    )
    assert missing_issues == []
