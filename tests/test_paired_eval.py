import json
import math
from pathlib import Path

import pytest

from peira.paired_eval import summarize_pairs


def test_frozen_norm_pairs() -> None:
    path = Path(__file__).parent / "fixtures" / "golden_paired_norm.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    expected = fixture["expected"]
    assert [math.hypot(*vector) for vector in fixture["inputs"]] == expected

    def verdict(predictions):
        # Decode frozen observations for this toy task.
        if predictions is None:
            return "missing"
        if isinstance(predictions, dict):
            assert predictions["reason"] in {"timeout", "evaluator_unavailable"}
            return "unscorable"
        correct = len(predictions) == len(expected) and all(
            type(value) in (int, float)
            and math.isfinite(value)
            and math.isclose(value, reference, rel_tol=0, abs_tol=fixture["absolute_tolerance"])
            for value, reference in zip(predictions, expected, strict=True)
        )
        return "pass" if correct else "fail"

    pairs = []
    for case in fixture["cases"]:
        pair = (verdict(case["math"]), verdict(case["code"]))
        assert pair == tuple(case["verdicts"]), case["id"]
        pairs.append(pair)

    assert summarize_pairs(iter(pairs)) == {
        "total_pairs": 8,
        "math": {"pass": 4, "fail": 2, "missing": 2, "unscorable": 0, "denominator": 6},
        "code": {"pass": 3, "fail": 3, "missing": 0, "unscorable": 2, "denominator": 6},
        "cells": {
            "math_pass_code_pass": 1,
            "math_pass_code_fail": 2,
            "math_fail_code_pass": 1,
            "math_fail_code_fail": 1,
        },
        "joint_correctness": {"numerator": 1, "denominator": 5},
        "missing_pairs": 2,
        "unscorable_pairs": 2,
    }
    assert summarize_pairs(reversed(pairs)) == summarize_pairs(pairs)


def test_empty_and_invalid_pairs() -> None:
    summary = summarize_pairs([])
    assert summary["joint_correctness"] == {"numerator": 0, "denominator": 0}
    assert all(count == 0 for count in summary["cells"].values())
    with pytest.raises(ValueError, match="invalid paired verdict"):
        summarize_pairs([("pass", "timeout")])


def test_missing_math_keeps_code_in_its_own_denominator() -> None:
    summary = summarize_pairs([("missing", "pass")])

    assert summary["total_pairs"] == 1
    assert summary["math"] == {"pass": 0, "fail": 0, "missing": 1, "unscorable": 0, "denominator": 0}
    assert summary["code"] == {"pass": 1, "fail": 0, "missing": 0, "unscorable": 0, "denominator": 1}
    assert summary["joint_correctness"] == {"numerator": 0, "denominator": 0}
    assert summary["missing_pairs"] == 1
    assert summary["unscorable_pairs"] == 0


def test_shared_exclusion_counts_each_pair_once() -> None:
    summary = summarize_pairs([("missing", "missing"), ("unscorable", "unscorable")])

    assert summary["missing_pairs"] == 1
    assert summary["unscorable_pairs"] == 1
