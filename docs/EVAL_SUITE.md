# Offline evaluation suite contract

`peira.eval-suite.v1` pins a GitHub dataset repository, its full lowercase
40-character Git commit ID, and a relative POSIX source path. The loader
validates the pin's syntax without fetching the commit, reading the referenced
file, or verifying dataset membership. The toy fixture uses a synthetic pin
and independently authored inline cases.

Load a local manifest with `benchmarks.eval_suite.load_eval_suite(Path(...))`.
Each task wraps an existing `DatasetCase` and supplies a versioned scorer ID
ending in `-vN`, such as `exact-match-math-v1`. Case `example_id` values are
unique within the suite and task order is preserved. The loader checks scorer
ID syntax. Resolving scorer IDs and versions is registry work under #64.

The gate declares the minimum pass rate, the maximum count of treatment
regressions, and an alpha for the paired McNemar test. These fields are
configuration for #66. The suite loader applies no statistical test.

The declared manifest objects reject unknown fields and unknown versions.
`DatasetCase.metadata` retains its existing extension-map semantics.
The loader also checks case shape, unique IDs and canonical paths.
The committed JSON Schema in `schemas/eval-suite.v1.json` describes the
structural contract.

Record the scorer version as part of each verdict. A version bump invalidates
prior results for the affected scorer. Rerun the affected cases under the new
version before comparing verdicts.

V1 supports inline classification, cloze, perplexity, and exact-match math.
Classification requires choices and an answer index. The other kinds require
an expected answer. The loader also checks that the index is within the choices.

The #69 VSET proving run requires a code-repair task representation and scorer
integration. The current inline task vocabulary has no code-repair kind.
Memory evaluation that
requires ordered episodes, history and evidence references, reset policy or
episode-level lineage should use a successor contract if those fields must
be validated.
