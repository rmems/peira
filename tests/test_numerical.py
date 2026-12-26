import json
from pathlib import Path

import pytest

from peira.numerical import score_numerical_v1

_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "golden_numerical_v1.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=lambda case: case["id"])
def test_numerical_golden(case: dict) -> None:
    observed = case["observed"]
    if "non_finite_index" in case:
        # JSON has no non-finite literals. Substitute IEEE NaN at replay time.
        observed = observed.copy()
        observed[case["non_finite_index"]] = float("nan")
    verdict = score_numerical_v1(
        _FIXTURE["reference"],
        observed,
        abs_tol=_FIXTURE["abs_tol"],
        rel_tol=_FIXTURE["rel_tol"],
    )
    assert verdict.scorer_id == "numerical-v1"
    assert (verdict.status, verdict.reason, verdict.denominator) == (
        case["status"], case["reason"], case["denominator"]
    ), (_FIXTURE["dataset"], case["id"], _FIXTURE["reference"], observed)


@pytest.mark.parametrize("expected", [[], [[0]], [float("inf")], [True]])
def test_bad_reference_raises_even_for_missing_response(expected) -> None:
    with pytest.raises(ValueError, match="reference"):
        score_numerical_v1(expected, None, abs_tol=0, rel_tol=0)


@pytest.mark.parametrize("abs_tol,rel_tol", [(-1, 0), (float("inf"), 0), (0, 1), (0, float("nan"))])
def test_invalid_tolerances(abs_tol, rel_tol) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        score_numerical_v1([0], None, abs_tol=abs_tol, rel_tol=rel_tol)


@pytest.mark.parametrize("non_finite", [10**400, float("nan")], ids=["overflow", "nan"])
@pytest.mark.parametrize("unsupported_first", [False, True])
def test_unsupported_element_takes_precedence(non_finite, unsupported_first) -> None:
    observed = ("bad", non_finite) if unsupported_first else (non_finite, "bad")
    verdict = score_numerical_v1([0, 0], observed, abs_tol=0, rel_tol=0)
    assert (verdict.status, verdict.reason, verdict.denominator) == (
        "unscorable", "unsupported_value", 0
    )


def test_overflow_in_numeric_vector_is_scored_as_failure() -> None:
    verdict = score_numerical_v1([0, 0], (10**400, 0), abs_tol=0, rel_tol=0)
    assert (verdict.status, verdict.reason, verdict.denominator) == ("fail", "non_finite", 1)
