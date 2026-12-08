# CLAUDE.md

See `AGENTS.md` for repository scope, toolchain and checks.

## Commands

Run from the repo root.

```bash
uv sync --frozen
uv run --frozen ruff check .
uv run --frozen pytest -q
uv run --frozen python scripts/run_smoke_benchmark.py --output-dir reports/smoke
```

Dataset and smoke fixtures work offline. Keep mock evidence distinct from
measured results and emit strict JSON for all report artifacts. Generated
reports are ignored by Git.
