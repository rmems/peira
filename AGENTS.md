# AGENTS.md

Guidance for coding agents (Amp, Codex, Cursor, Claude Code, and others) working in this repository.

## Purpose

`peira` is the post-training LLM evaluation harness. See `README.md` for
scope and the links to the training and dataset repositories.

Distribution and import name: `peira`.

## Layout

| Path | Contents |
|------|----------|
| `src/peira/` | Library package |
| `scripts/` | CLI entry points (`benchmark.py`, `run_smoke_benchmark.py`, ...) |
| `src/peira/benchmarks/` | Benchmark definitions |
| `configs/` | Sample benchmark, dataset and plot configs |
| `tests/` (+ `tests/fixtures/`) | pytest suite |
| `reports/`, `docs/` | Generated/sample reports and documentation |

## Toolchain

- Python **3.14** (`.python-version`; `requires-python >=3.14`).
- `uv` with the committed `uv.lock`. CI uses `astral-sh/setup-uv` with uv `0.13.1`.
- No GPU or CUDA requirement.

## Commands (from `.github/workflows/ci.yml`)

```bash
uv sync --frozen
uv run ruff check .
uv run pytest -q
uv run python scripts/run_smoke_benchmark.py --help
```

The smoke workflows exercise the LLM fixture and its report outputs.

## Conventions visible in the repo

- Lint with ruff using the rule set selected explicitly in `pyproject.toml` (`[tool.ruff.lint]`,
  `target-version = "py314"`). Import sorting (`I`) is intentionally not enabled yet.
- pytest runs with `pythonpath = [".", "src"]` (`[tool.pytest.ini_options]`).
- Use `uv sync --frozen`; don't regenerate `uv.lock` unless the change is about dependencies.
- Commit subjects mostly follow Conventional Commits (`feat(eval): ...`, `fix: ...`, `ci: ...`)
  with the PR number appended.
