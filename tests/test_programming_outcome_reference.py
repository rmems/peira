"""Replay invented programming outcomes without a runner or candidate code."""

import json
from collections import Counter
from pathlib import Path

import pytest

_FIXTURE = Path(__file__).parent / "fixtures" / "programming_outcome_reference.json"


def _classify(attempt: dict, expected: list[int]) -> str:
    match attempt["runner_status"]:
        case "completed":
            outputs = attempt["outputs"]
            if outputs == expected and all(type(value) is int for value in outputs):
                return "pass"
            return "wrong_answer"
        case "timeout":
            return "timeout"
        case "runner_unavailable":
            return "runner_unavailable"
        case other:
            raise ValueError(f"unexpected runner status: {other!r}")


def test_reference_outputs_and_verdict_accounting() -> None:
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    expected = []
    for check in fixture["checks"]:
        count = sum(check["start"] <= slot < check["stop"] for slot in range(10))
        assert count == check["expected"], check["id"]
        expected.append(count)

    attempts = fixture["attempts"]
    counts = Counter()
    for attempt in attempts:
        verdict = _classify(attempt, expected)
        assert verdict == attempt["verdict"], attempt["id"]
        counts[verdict] += 1

    accounting = fixture["expected_accounting"]
    assert counts == accounting["verdict_counts"]
    assert accounting["scored"] == {
        "numerator": counts["pass"],
        "denominator": sum(counts[verdict] for verdict in ("pass", "wrong_answer", "timeout")),
    }
    assert accounting["scheduled"] == {
        "numerator": counts["pass"],
        "denominator": len(attempts),
    }


@pytest.mark.parametrize("outputs", [[3.0, 2, 2, 0], [3, 2, 2, False]], ids=["float", "bool"])
def test_completed_outputs_require_integer_types(outputs) -> None:
    attempt = {"runner_status": "completed", "outputs": outputs}

    assert _classify(attempt, [3, 2, 2, 0]) == "wrong_answer"
