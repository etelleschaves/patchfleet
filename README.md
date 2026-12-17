# patchfleet

[![CI](https://github.com/etelleschaves/patchfleet/actions/workflows/ci.yml/badge.svg)](https://github.com/etelleschaves/patchfleet/actions/workflows/ci.yml)

A collection of programs to migrate code over many repositories in parallel using LibCST. Each repository is worked on in a separate worktree, and if any tests fail, the offending file(s) can be identified in $O(\log F)$ time using `git bisect`. All actions taken are logged, including the cost, in a DuckDB database. Actions are monitored and may be aborted by [`stopcast`](https://github.com/etelleschaves/stopcast).

There are a number of common pitfalls when attempting large migrations over many files. Simple search-and-replace will often alter program behavior; it will be unclear from the combined diffs of all changed files which, if any, cause tests to fail; and a program may spend considerable time and number of tokens trying to fix problems it cannot solve. Repositories are processed in parallel in separate worktrees, with LibCST used to make appropriate changes to as many files as possible in an order determined by the import graph. The resulting diffs are then tested using `pytest`, and if any tests fail a limited number of further changes may be made to try and fix them. If this fails then `git bisect` will identify the file responsible for failing tests, and it can be individually reverted. Thus only the minimum amount of good code is lost.

---

## Real OSS Benchmark (`7` Pinned Releases, `1,653` Upstream Tests)

7 releases of various libraries were selected to test against, totaling `359` `.py` files and `1,653` passing tests. These were: `pallets/click` `8.1.7`, `Textualize/rich` `v13.7.1`, `python-hyper/h11` `v0.14.0`, `jpadilla/pyjwt` `2.8.0`, `pallets/itsdangerous` `2.1.2`, `pallets/markupsafe` `2.1.3`, `pallets-eco/blinker` `1.7.0`.

| Repository (Pinned Tag) | Status | Files Changed | LibCST Rules Applied | Diff (`+/-`) | Upstream Tests | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Textualize/rich@v13.7.1` | `clean_pass` | 72 / 190 | 1,040 | +853 / -938 | 728 passed | 23.7s |
| `pallets/click@8.1.7` | `clean_pass` | 15 / 71 | 538 | +428 / -436 | 588 passed | 10.3s |
| `python-hyper/h11@v0.14.0` | `clean_pass` | 12 / 31 | 202 | +118 / -131 | 78 passed | 7.4s |
| `pallets/itsdangerous@2.1.2` | `clean_pass` | 8 / 16 | 40 | +35 / -36 | 66 passed | 4.2s |
| `jpadilla/pyjwt@2.8.0` | `clean_pass` | 6 / 27 | 26 | +20 / -23 | 147 passed | 3.8s |
| `pallets/markupsafe@2.1.3` | `clean_pass` | 2 / 15 | 9 | +9 / -9 | 36 passed | 3.0s |
| `pallets-eco/blinker@1.7.0` | `clean_pass` | 1 / 9 | 4 | +3 / -3 | 10 passed | 2.8s |
| **Total (`7/7` passing)** | **100%** | **116 / 359** | **1,859** | **+1,466 / -1,576** | **1,653 passed** | **25s wall (`4` workers)** |

### Real Edge Case Caught by `git bisect` & Repair Loop

With no check for PEP 563 compliance, 5 out of 7 migrated successfully. 4 required no further changes, and for `pallets/markupsafe` `2.1.3` a `TypeError` was raised at run time due to a union of types including a string name, so `from __future__ import annotations` was added. For the remaining 2 repositories `git bisect` identified `src/click/_compat.py` and `rich/__init__.py` as being responsible for failing tests. Both contained unions including string names, which when converted to use the `|` syntax caused an error at import time due to the lack of `from __future__ import annotations`. With appropriate changes to avoid altering such unions, 7 out of 7 repositories migrated successfully with no further changes, altering `116` files and applying `1,859` separate rules from LibCST, in about 25 seconds. 7 checkpoints were made.

### Built by a 10-Agent Swarm Monitored by `stopcast`

`patchfleet` itself was developed using 10 agents working in parallel on 10 separate worktrees, with `stopcast` monitoring progress. `221` actions were performed, estimated at `322,875` tokens. There were no false positives, and `stopcast` indicated readiness on 2 occasions. One defect in `stopcast` was identified as a result of running it against 10 worktrees in parallel, and this has been corrected.

---

## Quickstart & CLI

Requires Python `3.11+` and `uv` (or `pip`).

```bash
git clone https://github.com/etelleschaves/patchfleet.git
cd patchfleet
uv sync --extra dev
```

All operations are performed in a separate worktree for each repository, with appropriate git configuration set per worktree, so there should be no alteration to the original repos. No API keys are required to use most functionality, relying on various deterministic transformations implemented in LibCST to migrate from Pydantic v1 to v2, apply various typing changes applicable to Python 3.11 and later, and replace calls to `datetime.utcnow`. Further repairs may be specified by supplying `--repair-cmd`. Full details of all actions performed, files altered, results of bisects and so on, are stored in the database and an HTML report generated.

```bash
# 1. Scan any Python repository for import cycles, Pydantic v1, and legacy typing hotspots
uv run patchfleet scan /path/to/repo

# 2. Migrate a single local or remote Git repository inside an isolated worktree
uv run patchfleet migrate /path/to/repo --pack all --report report.html

# 3. Reproduce the 7-repo public OSS benchmark manifest in parallel
uv run patchfleet batch artifacts/oss_manifest.json --workers 4 --report report.html

# 4. Inspect DuckDB ROI and telemetry metrics
uv run patchfleet ledger patchfleet.duckdb
```

---

## Architecture

```text
src/patchfleet/
├── models.py               # Shared dataclasses across all 10 subsystems
├── sandbox.py              # Isolated detached Git worktrees & structured pytest runner
├── analyzer.py             # AST import graph, Tarjan SCC cycle-breaking, hotspot scan
├── codemods/
│   ├── pydantic_v2.py      # LibCST Pydantic v1 -> v2 (@field_validator, ConfigDict, model_dump)
│   └── modern_typing.py    # LibCST PEP 585/604, import pruning, PEP 563 guard, datetime.utcnow
├── repair.py               # Bounded repair loop, OpenHands JSONL tracer, --repair-cmd hook
├── governor.py             # stopcast conformal runtime supervisor & Git checkpointing
├── bisect.py               # Atomic per-file commits + O(log F) git-bisect culprit isolation
├── verify.py               # AST syntax check, Ruff F-series check, secret-in-diff scanner
├── ledger.py               # DuckDB telemetry & ROI ledger
├── report.py               # Zero-dependency standalone HTML diff & KPI report
├── engine.py               # Parallel multi-repo orchestrator
└── cli.py                  # Typer CLI (scan, migrate, batch, ledger, version)
```

Run tests and linter:

```bash
uv run pytest
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
