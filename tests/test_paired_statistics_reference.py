"""Check frozen statistical references without a runner or release gate."""

import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import pytest

_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "paired_statistics_reference.json").read_text(
        encoding="utf-8"
    )
)


def _wilson_reference(passes: int, total: int, confidence: float) -> tuple[float, float]:
    proportion = passes / total
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    adjustment = z**2 / total
    center = (proportion + adjustment / 2) / (1 + adjustment)
    radius = z * math.sqrt((proportion * (1 - proportion) + adjustment / 4) / total)
    radius /= 1 + adjustment
    return center - radius, center + radius


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=lambda case: case["id"])
def test_paired_statistics_reference(case: dict) -> None:
    pairs = case["pairs"]
    expected = case["expected"]
    counts = Counter(tuple(pair) for pair in pairs)
    improvements = counts[False, True]
    regressions = counts[True, False]
    assert [counts[False, False], improvements, regressions, counts[True, True]] == (
        expected["cell_counts"]
    )

    discordant = improvements + regressions
    tail = sum(math.comb(discordant, k) for k in range(min(improvements, regressions) + 1))
    exact_p = min(Fraction(1), Fraction(2 * tail, 2**discordant))
    assert exact_p == Fraction(*expected["mcnemar_p_value"])

    total = len(pairs)
    assert total == expected["denominator"]
    assert [sum(control for control, _ in pairs), sum(treatment for _, treatment in pairs)] == (
        expected["passes"]
    )
    for passes, interval in zip(expected["passes"], expected["wilson_intervals"], strict=True):
        assert _wilson_reference(passes, total, _FIXTURE["confidence_level"]) == pytest.approx(
            interval, abs=1e-12, rel=0
        )
