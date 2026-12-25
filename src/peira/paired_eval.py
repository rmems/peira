"""Summarize supplied math and implementation verdicts without evaluating responses."""

from collections import Counter
from collections.abc import Iterable
from itertools import product
from typing import Literal

Status = Literal["pass", "fail", "missing", "unscorable"]
_SCORED = ("pass", "fail")
_STATUSES = (*_SCORED, "missing", "unscorable")


def summarize_pairs(pairs: Iterable[tuple[Status, Status]]) -> dict:
    """Count one (math, code) verdict pair per case.

    Each side's pass rate uses its own pass + fail denominator. The four
    cells and joint correctness use only cases where both sides were scored.
    Missing and unscorable pair counts each use all cases as the denominator
    and may overlap when the two sides have different exclusion statuses.
    """
    counts: Counter[tuple[Status, Status]] = Counter()
    for math, code in pairs:
        if math not in _STATUSES or code not in _STATUSES:
            raise ValueError(f"invalid paired verdict: {(math, code)!r}")
        counts[math, code] += 1

    total = counts.total()
    cells = {
        f"math_{math}_code_{code}": counts[math, code]
        for math, code in product(_SCORED, repeat=2)
    }

    return {
        "total_pairs": total,
        "math": _summarize_side(counts, 0),
        "code": _summarize_side(counts, 1),
        "cells": cells,
        "joint_correctness": {
            "numerator": cells["math_pass_code_pass"],
            "denominator": sum(cells.values()),
        },
        "missing_pairs": _count_pairs_with(counts, "missing"),
        "unscorable_pairs": _count_pairs_with(counts, "unscorable"),
    }


def _summarize_side(counts: Counter[tuple[Status, Status]], index: int) -> dict[str, int]:
    statuses = dict.fromkeys(_STATUSES, 0)
    for pair, count in counts.items():
        statuses[pair[index]] += count
    return {**statuses, "denominator": statuses["pass"] + statuses["fail"]}


def _count_pairs_with(counts: Counter[tuple[Status, Status]], status: Status) -> int:
    return sum(count for pair, count in counts.items() if status in pair)
