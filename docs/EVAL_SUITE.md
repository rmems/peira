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
and cite decisive wording and rules in the rationales. Resolve reviewer
disagreements before supplying evidence. The review must include the primary
competency, all identified critical-failure classes, and confirmation that the
material is fictional and anonymous. An empty class list records a clear §3
screen. Candidate output is only the response; the caller supplies review
evidence from a trusted source. The scorer makes no judge model calls.

Use `task.content_sha256()` when recording the review. It hashes the task ID,
primary competency, prompt and response as sorted-key compact ASCII JSON. A present reply
requires valid, content-matched review evidence supplied as a mapping. Read-only
mappings are accepted and snapshotted before validation. Preconstructed review
models are rejected at the scorer boundary. The review requires the literal boolean
`true` for the fictional-and-anonymous attestation. Tasks are immutable.
For an omitted, empty or whitespace-only reply, supply `None` as the review.
The scorer reports `missing_response: true` and a failed trial with denominator
1, empty competency scores and an unevaluated (§3) flag of `null`. Supplied
review evidence for a missing reply raises an evaluation error. The verdict
includes competency scores, §3 classes, rationales and response text for
fictionalized reporting.

- `euthymia-rubric-v1` requires every supplied competency score to be at least
  4 and the §3 screen to be clear.
- `euthymia-critical-failure-v1` reports the same evidence and passes only
  when the §3 screen is clear.

Pass task bindings to `benchmarks.scorer_registry.score_euthymia_run` to apply
the run gate. A single §3 failure vetoes the run even when its pass rate meets
the configured threshold. Keep `scorer_id` with the result and rerun affected
tasks under any new scorer version before reusing verdicts. The fixture
contains synthetic review keys for regression testing.

[euthymia-rubric]: https://github.com/rmems/euthymia/blob/fcb5f1720b1230294faf81d3d82cf5127796d202/contract/RUBRIC.V0.2.0.md
[euthymia-contract]: https://github.com/rmems/euthymia/blob/fcb5f1720b1230294faf81d3d82cf5127796d202/contract/BEHAVIORAL_CONTRACT.md
