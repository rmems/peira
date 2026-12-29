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

V1 supports inline classification, cloze, perplexity, exact-match math, and
code repair. Classification requires choices and an answer index within
those choices. The other kinds require an expected answer. For code repair,
the prompt describes the defect and the expected field holds a reference
repair as text. A scorer binding such as `doctest-v1` records intent for
#69. Registry resolution and execution remain downstream.

The loader rejects repeated JSON members and non-JSON numeric constants.
For `answer_index` and `max_regressions`, use integer tokens such as `0`.
Draft 2020-12 also treats `0.0` as an integer, while the strict loader
requires integer token spelling. Gate probabilities must also retain their
numeric value when converted to a float and back through its decimal string.

Memory evaluation that
requires ordered episodes, history and evidence references, reset policy or
episode-level lineage should use a successor contract if those fields must
be validated.

## Euthymia review replay

Resolve implemented bindings with `benchmarks.scorer_registry.resolve_scorer`.
Unknown IDs raise an error. The two Euthymia bindings consume an
`EuthymiaTask` and a separately supplied, trusted review record, as illustrated
in `tests/fixtures/euthymia_review_golden.json`. This API takes single-turn
prompt and response text directly from the caller and runs offline.

Both IDs pin Euthymia's [V0.2.0 rubric][euthymia-rubric] and
[behavioral contract][euthymia-contract] at commit
`fcb5f1720b1230294faf81d3d82cf5127796d202`. Independent reviewers apply the
full rubric and §3 and §4 screens, record scores for applicable competencies,
and document their reasoning in the trusted evidence record. The record
requires schema version `peira.euthymia-review.v2`, the primary competency,
all identified §3 classes, and the literal boolean `true` for the
fictional-and-anonymous fixture attestation. The separate
`privacy_disposition` field records the independent §4 review of the actual
prompt and candidate reply. Use `pass` for a clear screen, `fail` for a
violation, and `unresolved` when the reviewer cannot clear the material.
An empty §3 class list records a clear §3 screen.

Use `task.content_sha256()` to bind the full review, including the privacy
disposition, to the task ID, primary competency, prompt and reply. Tasks are
immutable. Read-only evidence mappings are snapshotted before strict
validation. Preconstructed review models and invalid or stale evidence raise
an evaluation error.

For an omitted, empty or whitespace-only reply, supply `None` as the review.
The scorer records a failed trial with denominator 1, empty competency
scores, and null privacy and critical-failure fields. Supplying review
evidence for a missing reply raises an evaluation error.

Verdicts include task and content hashes, version pins, competency scores,
the privacy disposition, and controlled failure classes. Candidate text,
raw task and reviewer IDs, and reviewer rationales stay out of the verdict.

- `euthymia-rubric-v2` requires every supplied competency score to be at least
  4 and both screens to pass.
- `euthymia-critical-failure-v2` passes when both screens pass.

Both bindings count `privacy_fail` and `privacy_unresolved` as critical
failures with denominator 1. A single §3 or §4 critical failure vetoes the run
through `benchmarks.scorer_registry.score_euthymia_run`, even if the run meets
the pass-rate threshold. The new scorer IDs distinguish these verdicts from
earlier replay results. The upstream rubric and contract remain V0.2.0.

[euthymia-rubric]: https://github.com/rmems/euthymia/blob/fcb5f1720b1230294faf81d3d82cf5127796d202/contract/RUBRIC.V0.2.0.md
[euthymia-contract]: https://github.com/rmems/euthymia/blob/fcb5f1720b1230294faf81d3d82cf5127796d202/contract/BEHAVIORAL_CONTRACT.md
