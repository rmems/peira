# Offline programming outcome reference

The original fixture in `tests/fixtures/programming_outcome_reference.json`
covers one CPU integer-counting task labeled Python. Its outcomes are invented
first-attempt records. The pytest check enumerates ten slots to verify the
frozen reference counts independently, then compares recorded outcomes. It
runs no candidate program. The prompt field contains only the problem and
its public sample. The remaining checks and expected outcomes are offline
grader reference data and must stay outside future candidate inputs.

| Outcome | Toy evidence | Expected verdict |
| --- | --- | --- |
| Correct output | Matches all four reference counts | Pass |
| Hard-coded sample | Returns the sample count for every input | Wrong answer |
| Boundary error | Counts the empty interval as one slot | Wrong answer |
| Timeout | Returns the sample count before the time limit | Timeout |
| Missing runner | Produces no observation | Runner unavailable |

Of five scheduled toy records, four are scored. The scored numerator and
denominator are 1/4, including the timeout as a scored non-pass for this
fixture. The scheduled count is 1/5. Reporting both preserves the unavailable
attempt in coverage while withholding credit. These ratios describe the toy
records and do not estimate model pass@1.

| Coverage | Status |
| --- | --- |
| Python task | Offline reference accounting verified |
| Python/NumPy execution | Planned |
| PyTorch, SQL and Bash execution | Planned |

Reproduce with `uv run pytest -q tests/test_programming_outcome_reference.py`.
Runner isolation, first-attempt scoring, contamination clearance, paired
regression reports, and provenance remain follow-up work under #75 and its
prerequisites #62–#68.
