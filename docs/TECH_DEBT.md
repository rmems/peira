# Technical debt register

Inventory taken 2026-09-07 against `main` at `6efd00d`.

Every entry below was **reproduced**, not inferred — the evidence column says how.
Ranked by return on investment: confirmed impact and blast radius over the risk
and effort of landing a fix. Line references are against `6efd00d`; entries
already in flight name their PR.

Status legend: **open** · **in review** · **done**.

Quantization tooling is tracked under [#72](https://github.com/rmems/peira/issues/72). Its earlier debt entries remain in the repository history.

---

## P0 — confirmed live defects with small, safe fixes

### D1 · Report JSON is not valid JSON · *done*

The shared writer converts non-finite metrics to JSON null and rejects bare
NaN and Infinity. Coverage is in `tests/test_reporting_json_safety.py`.

### D3 · Generated artifacts are not ignored · *in review — [#30](https://github.com/rmems/peira/pull/30)*

`.gitignore`

Covered only `__pycache__/` and `*.pyc`, while every documented entrypoint
writes into `reports/` by default.

**Evidence** — running the README quickstart left **11 untracked files**, so
`git add -A` silently commits run artifacts and `git status` stops being a
useful signal.

---

## P1 — unsafe defaults and real failure modes

### D4 · Run provenance outside a Git checkout · *done*

The runner records unknown commit and branch values when Git is unavailable.

### D5 · Benchmark report ID collisions · *done*

Benchmark IDs include a random suffix so concurrent runs get distinct output
paths even when they start in the same millisecond.

### D6 · Workflow unsafe defaults and a dead trigger · *done*

CI and smoke workflows declare read-only permissions. The automated gates run
on pull requests and the default branch.

---

## P2 — maintainability and coverage

### D7 · Missing CI linter · *done*

CI runs Ruff using the rules and version range in `pyproject.toml`.

### D9 · Duplicate telemetry field lists · *done*

The empty row derives its hardware fields from `SystemSnapshot`.

### D12 · `metrics_to_row` is a dead passthrough · *open*

`src/benchmarks/reporting.py:35` — `row = asdict(metrics); return row`. Adds a name
and an import edge, nothing else. Inline it or give it a reason to exist.

### D13 · No issue templates or contributing guide · *open — [issue #18](https://github.com/rmems/peira/issues/18)*

Already filed and labelled P3; recording it here so the register matches the
tracker.

### D14 · Actions are tag-pinned, not SHA-pinned · *open*

`actions/checkout@v4`, `actions/setup-python@v5`, `astral-sh/setup-uv@v5`,
`actions/upload-artifact@v4`. Mutable tags mean a compromised or retagged
release runs with whatever token scope the job has. Now that D6 has pinned those
scopes to `contents: read`, the exposure is small — worth doing, not urgent.
