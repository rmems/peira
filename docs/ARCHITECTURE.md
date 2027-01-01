# Architecture

## Scope

Peira provides datasets, scorers, run provenance, and reports for evaluation of
locally trained LLMs. [Agoge-Forger](https://github.com/rmems/agoge-forger)
produces checkpoints, and [Synthetic Factory](https://github.com/rmems/synthetic-factory)
produces evaluation datasets. [Magere-Brug](https://github.com/rmems/magere-brug)
owns quantization qualification and archived experiment tooling.

## Dataset case protocol

Loader rows remain `DatasetRecord` (`prompt`, `reference`, `choices`, `answer_index`) so the benchmark runner and `MetricsAccumulator` stay unchanged.

The canonical scored unit is `peira.benchmarks.cases.DatasetCase`:

| Field | Role |
|-------|------|
| `example_id` | Stable id, `{dataset}:{split}:{index:04d}` when a fixture omits one |
| `dataset` / `split` | Family name (`lambada`, `hellaswag`, `wikitext2`, `gsm8k`, `piqa`, `arc_easy`) and split |
| `prompt` | Model input |
| `choices` / `answer_index` | Present only for classification (HellaSwag, PIQA, ARC-Easy) |
| `expected` | Cloze word, WikiText continuation, or GSM8K final answer |
| `task` | `classification` · `cloze` · `perplexity` · `exact_match_math` |
| `source` / `metadata` | `jsonl` plus local path, row index, and documented HF id (never fetched here) |

Adapters: `record_to_case`, `case_to_record`, `cases_from_loaded`. Offline samples live in `configs/datasets/*.sample.jsonl` and load through `peira.benchmarks.case_loading.load_sample_cases` with no network access.

Golden scorers (`peira.benchmarks.scorers`) are deterministic. Failures always name `dataset`, `example_id`, `expected`, and `observed`. Inputs and expected outputs are pinned in `tests/fixtures/golden_scorers.json`.

## Runner and reporting

The offline mock smoke harness exercises dataset loading, language scoring,
and report generation without model weights. Host and GPU telemetry records the
run environment. SWE-bench-Live ingest and rankings use archived baseline runs.

## CI

CI checks the locked environment, lint, tests, and CLI help. Mini Eval Smoke
runs the LLM fixture end to end and verifies its JSON and CSV outputs.

## Evidence envelope (RM-1894)

`peira.evidence` defines the versioned record (`schema_version` 1) every
new result should use; `evidence_io` round-trips it through JSON, CSV and Markdown.

Independent axes (none is inferred from another):

| Field | Values |
|-------|--------|
| `workload_track` | likelihood, generation, temporal, tool_execution |
| `architecture` | free string (dense, moe, snn, ...) — never a track |
| `execution_kind` | mock, metadata_only, imported, measured |
| `data_provenance` | fixture, synthetic, real, unknown (an imported file may hold fixture data) |
| per-metric `provenance` | preset, mock_computed, imported, measured, unavailable |
| `capabilities` | what the adapter declared; a quantization profile grants none |

Rules enforced by validation: `ok` metrics need a finite value plus native
name/unit/definition; unavailable/unsupported/error metrics carry `value=None`
and cannot become `0.0`; `metadata_only` records
cannot claim any metric; `preset` provenance is mock-only; imported values need
`source_artifact_sha256`; a `requested_data_provenance` that differs from the
data actually used is rejected (no silent toy substitution); a workload track
needs its capability declared. Records also carry engine/task/scorer/data/
model/runtime versions, seed, budget and `environment_identity` (use the
existing `EnvironmentFingerprint` digest).

Legacy payloads (artifact-smoke rows, matrix cells; no `schema_version`) load
through `load_evidence`, which runs the `_MIGRATIONS` chain; their former
throughput/latency/VRAM become `preset`, other values `mock_computed`, failed
rows stay unavailable. These readers preserve existing evidence archives.

Mock speed/VRAM presets live only in `src/peira/benchmarks/fixture_presets.py`
(`mock_performance` refuses any non-mock execution kind). `QuantizationProfile`
`speed_tps`/`vram_gb` are optional fixture overrides.

### Adding an adapter

Implement `peira.benchmarks.models.ModelAdapter`: `predict`, `token_logprobs`,
`profile`, `spec`, plus `execution_kind` and `capabilities` (a `frozenset` of
`Capability`). Report real values as `measured`/`imported` metrics or an
unavailable status. No registry, scheduler or execution framework is added.

### Reused APIs / residual custom code

Reused: Pydantic, `write_json`/`write_csv`/`json_safe`,
`EnvironmentFingerprint`. Custom: the envelope
models, one v0→v1 migration, and the flat row mapping shared by CSV/Markdown.
