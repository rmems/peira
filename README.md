# peira

Post-training evaluation harness for locally trained LLMs — custom task suites,
verification-based scoring, and per-run provenance. Contamination checks and
go/no-go gates are on the evaluation roadmap: peira reports metric availability
and provenance, and does not decide whether a run passes.

Repository slug: **`peira`** (renamed 2026-11-23; the old URL redirects).
Distribution name / import package: **`peira`** / **`peira`**.

`peira` is the `[project].name` in `pyproject.toml`. It is not published on PyPI. Install from a clone of this repository.

## Role

Peira owns the evaluation harness for locally trained LLMs. The post-training
track pairs checkpoints from [agoge-forger](https://github.com/rmems/agoge-forger)
with held-out data from [synthetic-factory](https://github.com/rmems/synthetic-factory).
The repository includes offline dataset loaders, scorers and evidence reporting,
plus SWE-bench-Live baseline ingest and rankings.

[Magere-Brug](https://github.com/rmems/magere-brug) owns quantization evaluation.
See [the migration tracker](https://github.com/rmems/peira/issues/72) for the
handoff ingestion, old experiment reports and quantization campaigns.

## Install

Python 3.14 or newer is required (`requires-python` in `pyproject.toml`; `.python-version` pins 3.14).

From a clone, [uv](https://docs.astral.sh/uv/) 0.13.1 installs the locked runtime and dev dependencies (including pytest and ruff):

```bash
uv sync --frozen
```

`uv sync` without `--frozen` also works when `uv.lock` matches `pyproject.toml`. CI uses `uv sync --frozen`.

An editable install with Python 3.14 pulls runtime dependencies only (not the dev group, and not the lockfile pins):

```bash
python3.14 -m pip install -e .
```

A Python older than 3.14 cannot install this package. There is no `pip install peira` from PyPI.

Examples below that call `python scripts/...` need the project environment. Use `uv run python scripts/...`, or activate `.venv` after `uv sync` (`source .venv/bin/activate`).

## Quickstart

Mock sample benchmark (after the install above).

With uv:

```bash
uv run python scripts/benchmark.py --config configs/benchmark.sample.json
```

After `python3.14 -m pip install -e .` in an activated virtual environment, the same script does not need uv:

```bash
python scripts/benchmark.py --config configs/benchmark.sample.json
```

Build and install a wheel, then run the same CLI from any working directory:

```bash
uv build --wheel
python3.14 -m pip install dist/peira-*.whl
peira --config /path/to/benchmark.json
```

For an offline run, supply local JSONL inputs. Relative dataset paths are
resolved from the config file's directory. The checkout's sample config
and its dataset files can be used together with an installed wheel.

Reports land under `reports/json` and `reports/csv` by default.

## Headless archived reports

Regenerate per-track plots and Markdown summaries without running a benchmark:

```bash
uv run --extra plots python scripts/plot_reports.py \
  --input tests/fixtures/plot_evidence.sample.json \
  --config configs/plots.sample.json --output-dir reports
```

Writes PNGs to `reports/plots/`, a linked summary to
`reports/markdown/plot-report.md`, and traceable JSON/CSV summaries. This example
is **fixture evidence, not qualified execution**. For archived runs, replace the
input with prepared summaries in the archived evidence format.
Matplotlib is optional; `--no-plots` generates summaries without the `plots` extra.

Values, failures, unavailable metrics and upstream SciPy-prepared intervals are
retained, never averaged or estimated by rendering. Incompatible or incomplete
cohorts are separated. See [the rendering contract and limitations](docs/REPORTING.md)
for how to supply language, agent and temporal evidence.

## Rename compatibility

The 2026-11 `combine-for-AI` → `peira` rename changed on-disk schema
identifiers and field names deliberately; pre-rename artifacts are **rejected,
not migrated**, so they cannot be silently misread:

- **Dataset cache**: the normalized HF cache schema moved from
  `combine.normalized_hf_cache.v4` to `peira.normalized_hf_cache.v4`, the
  default cache dir moved to `~/.cache/peira/datasets`, and the
  `COMBINE_DATASET_CACHE*` environment variables are now `PEIRA_DATASET_CACHE*`.
  A pre-rename cache pair in an explicit `cache_dir` now raises a clear error
  instead of silently scoring bundled fixtures — rebuild it by running once
  with fetching enabled.
- **Report inputs**: `combine.plot-evidence.v1` archives,
  `combine.plot-config.v1` configs, and `combine_for_ai.evidence` records are
  rejected by name; regenerate them as their `peira.*` equivalents.

## Tracking

Post-training evaluation culminates in [the first end-to-end acceptance run](https://github.com/rmems/peira/issues/69).

## License

Apache License 2.0. Copyright Raul Cardenas Montoya. See [`LICENSE`](LICENSE).

## Docs

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
