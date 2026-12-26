"""Offline numerical-v1 scoring for non-empty rank-one binary64 vectors."""

import math
from dataclasses import dataclass
from typing import ClassVar, Literal


@dataclass(frozen=True)
class NumericalVerdict:
    scorer_id: ClassVar[str] = "numerical-v1"
    status: Literal["pass", "fail", "missing", "unscorable"]
    reason: str

    @property
    def denominator(self) -> int:
        return int(self.status in ("pass", "fail"))


def _is_numeric_scalar(value: object) -> bool:
    return type(value) in (int, float)


def _binary64(value: object) -> float:
    if not _is_numeric_scalar(value):
        raise TypeError("expected a numeric scalar")
    return float(value)


def _finite_reference(expected: list[int | float] | tuple[int | float, ...]) -> list[float]:
    if not isinstance(expected, (list, tuple)) or not expected:
        raise ValueError("reference must be a non-empty rank-one numeric vector")
    try:
        reference = [_binary64(value) for value in expected]
    except (TypeError, OverflowError) as exc:
        raise ValueError("reference must contain finite binary64 values") from exc
    if not all(map(math.isfinite, reference)):
        raise ValueError("reference must contain finite binary64 values")
    return reference


def _compare_vector(
    observed: list | tuple, reference: list[float], abs_tol: float, rel_tol: float
) -> NumericalVerdict:
    if len(observed) != len(reference) or any(isinstance(value, (list, tuple)) for value in observed):
        return NumericalVerdict("fail", "shape_mismatch")
    if not all(map(_is_numeric_scalar, observed)):
        return NumericalVerdict("unscorable", "unsupported_value")
    try:
        values = list(map(float, observed))
    except OverflowError:
        return NumericalVerdict("fail", "non_finite")
    return _compare_values(values, reference, abs_tol, rel_tol)


def _compare_values(
    values: list[float], reference: list[float], abs_tol: float, rel_tol: float
) -> NumericalVerdict:
    if not all(map(math.isfinite, values)):
        return NumericalVerdict("fail", "non_finite")
    for value, target in zip(values, reference, strict=True):
        if not math.isclose(value, target, abs_tol=abs_tol, rel_tol=rel_tol):
            return NumericalVerdict("fail", "outside_tolerance")
    return NumericalVerdict("pass", "within_tolerance")


def _validate_tolerances(abs_tol: float, rel_tol: float) -> tuple[float, float]:
    try:
        abs_tol = _binary64(abs_tol)
        rel_tol = _binary64(rel_tol)
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid numerical tolerance") from exc
    if not (0 <= abs_tol < math.inf and 0 <= rel_tol < 1):
        raise ValueError("invalid numerical tolerance")
    return abs_tol, rel_tol


def score_numerical_v1(
    expected: list[int | float] | tuple[int | float, ...],
    observed: object,
    *,
    abs_tol: float,
    rel_tol: float,
) -> NumericalVerdict:
    """Score frozen data with elementwise math.isclose and exact shape matching.

    The inclusive bound is max(abs_tol, rel_tol * max(abs(observed), abs(reference))).
    Only Python int and float elements are converted to binary64. A missing
    response is None. Numeric scalars and nested sequences have the wrong
    shape. For a shape-matched vector, any unsupported element makes the
    whole response unscorable before checking for non-finite values or
    conversion overflow. Invalid reference data or
    tolerances raise ValueError, even when the response is missing.
    """
    abs_tol, rel_tol = _validate_tolerances(abs_tol, rel_tol)
    reference = _finite_reference(expected)
    if observed is None:
        return NumericalVerdict("missing", "no_response")
    if isinstance(observed, (list, tuple)):
        return _compare_vector(observed, reference, abs_tol, rel_tol)
    if _is_numeric_scalar(observed):
        return NumericalVerdict("fail", "shape_mismatch")
    return NumericalVerdict("unscorable", "unsupported_response")
