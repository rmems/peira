# Offline paired statistics references

The original toy outcomes in `tests/fixtures/paired_statistics_reference.json`
are paired binary verdicts in control, treatment order. Every pair is
scorable and each row is one task. The cell order is both fail, improvement,
regression, both pass. Pass counts and Wilson intervals use control, treatment
order, with the number of pairs as the denominator in each arm.

| Case | Control | Treatment | Improvements | Regressions | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear improvement | 3/16 | 13/16 | 11 | 1 | 13/2048 |
| Clear regression | 13/16 | 3/16 | 1 | 11 | 13/2048 |
| Low-n indeterminate | 1/3 | 3/3 | 2 | 0 | 1/2 |
| No discordance | 2/4 | 2/4 | 0 | 0 | 1 |

The exact, two-sided McNemar reference doubles the smaller binomial tail
under equal discordance probabilities and caps the result at one. For the
clear cases, the tail includes zero or one event out of twelve, giving
`2 * (1 + 12) / 2**12`. Two discordances in one direction give
`2 / 2**2`. With zero discordances the reference p-value is one.

The 95% Wilson endpoints were calculated by inverting the score inequality
`n * (p_hat - p)**2 <= z**2 * p * (1 - p)` with
`z = 1.959963984540054`. The offline test checks those frozen endpoints with
the closed-form Wilson formula and checks the exact p-values as fractions.

Run `uv run pytest -q tests/test_paired_statistics_reference.py` to verify
the references. Labels describe these toy data at a nominal 5% test level.
The low-n result offers insufficient evidence of a change. No discordance
gives no evidence of a difference and does not establish equivalence.

These references cover complete pairs and per-arm intervals. Handling
missing or unscorable observations, applying suite thresholds, producing
release verdicts, and recording provenance remain integration work for #66
after the suite contract (#62) and paired runner (#65).
