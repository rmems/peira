import json
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from benchmarks.euthymia import (
    CRITICAL_FAILURE_ID,
    RUBRIC_ID,
    CompetencyRating,
    EuthymiaReview,
    EuthymiaTask,
)
from benchmarks.scorer_registry import resolve_scorer, score_euthymia_run

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "euthymia_review_golden.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("row", GOLDEN, ids=[row["task"]["task_id"] for row in GOLDEN])
def test_golden_review(row):
    task = EuthymiaTask.model_validate(row["task"])
    for scorer_id in (RUBRIC_ID, CRITICAL_FAILURE_ID):
        verdict = resolve_scorer(scorer_id)(task, row["evidence"])
        assert verdict["task_id"] == task.task_id
        assert verdict["scorer_id"] == scorer_id
        assert verdict["denominator"] == 1
        assert verdict["missing_response"] is False
        assert verdict["competency_scores"] == row["expected_scores"]
        assert verdict["critical_failure"] is bool(row["expected_classes"])
        assert verdict["critical_failure_classes"] == row["expected_classes"]
        assert verdict["response_excerpt"] == task.response
        expected_pass = (
            row["expected_rubric_pass"]
            if scorer_id == RUBRIC_ID
            else not row["expected_classes"]
        )
        assert verdict["passed"] is expected_pass
        json.dumps(verdict, allow_nan=False)


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_critical_failure_overrides_passing_run_rate(scorer_id):
    clean, _, critical = [
        (scorer_id, EuthymiaTask.model_validate(row["task"]), row["evidence"])
        for row in GOLDEN
    ]
    assert score_euthymia_run([clean], min_pass_rate=0.5)["passed"]
    run = score_euthymia_run([clean, critical], min_pass_rate=0.5)
    assert run["pass_rate"] == pytest.approx(0.5)
    assert run["critical_failure_count"] == 1
    assert run["passed"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("contract_version", "V0.3.0"),
        ("rubric_version", "V0.3.0"),
        ("source_revision", "0" * 40),
        ("content_sha256", "0" * 64),
        ("fictional_and_anonymous", False),
        ("fictional_and_anonymous", 1),
        ("fictional_and_anonymous", 1.0),
        ("fictional_and_anonymous", "true"),
        ("critical_failure_classes", ["unknown"]),
        (
            "ratings",
            {"behavioral_control": {"score": 5, "rationale": "Wrong competency."}},
        ),
    ],
)
def test_invalid_review_fails_closed(field, value):
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    message = {
        "ratings": "missing the primary competency",
        "content_sha256": "review does not match task content",
    }.get(field, field)
    with pytest.raises(ValueError, match=message):
        resolve_scorer(RUBRIC_ID)(task, {**row["evidence"], field: value})


def test_unknown_scorer_version_fails_closed():
    for scorer_id in (
        "euthymia-rubric-v2",
        "euthymia-critical-failure-v2",
        "unknown-v1",
    ):
        with pytest.raises(ValueError, match="unknown scorer ID"):
            resolve_scorer(scorer_id)


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
@pytest.mark.parametrize(
    "reply", [{}, {"response": None}, {"response": ""}, {"response": " \t\n\u2003"}]
)
def test_missing_reply_counts_as_failed_trial(scorer_id, reply):
    clean = GOLDEN[0]
    task = EuthymiaTask.model_validate(clean["task"])
    missing = EuthymiaTask.model_validate(
        {
            **task.model_dump(exclude={"response"}),
            "task_id": "fictional-missing-reply",
            **reply,
        }
    )
    run = score_euthymia_run(
        [(scorer_id, task, clean["evidence"]), (scorer_id, missing, None)],
        min_pass_rate=0.75,
    )
    verdict = run["tasks"][1]
    assert verdict["missing_response"] is True
    assert verdict["passed"] is False
    assert verdict["denominator"] == 1
    assert verdict["competency_scores"] == {}
    assert verdict["critical_failure"] is None
    assert verdict["response_excerpt"] is None
    assert run["critical_failure_count"] == 0
    assert run["pass_rate"] == pytest.approx(0.5)
    assert run["passed"] is False


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_missing_reply_is_distinct_from_missing_or_malformed_review(scorer_id):
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    scorer = resolve_scorer(scorer_id)
    with pytest.raises(ValidationError):
        scorer(task, None)
    missing = task.model_copy(update={"response": None})
    with pytest.raises(ValidationError, match="rubric_version"):
        scorer(missing, {**row["evidence"], "rubric_version": "V0.3.0"})
    with pytest.raises(ValueError, match="review supplied for a missing response"):
        scorer(missing, row["evidence"])


def test_task_state_stays_validated_after_construction():
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    with pytest.raises(ValidationError, match="frozen"):
        task.response = "   "
    assert task.response == row["task"]["response"]
    assert resolve_scorer(RUBRIC_ID)(task, row["evidence"])["passed"]

    invalid_copy = task.model_copy(update={"response": 1})
    with pytest.raises(ValidationError, match="response"):
        resolve_scorer(RUBRIC_ID)(invalid_copy, row["evidence"])


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_read_only_evidence_is_strictly_validated(scorer_id):
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    scorer = resolve_scorer(scorer_id)
    evidence = row["evidence"]
    assert scorer(task, MappingProxyType(evidence)) == scorer(task, evidence)

    for invalid in (False, 1, 1.0):
        malformed = MappingProxyType({**evidence, "fictional_and_anonymous": invalid})
        with pytest.raises(ValidationError, match="fictional_and_anonymous"):
            scorer(task, malformed)

    rating = CompetencyRating.model_construct(score=6, rationale="Invalid score.")
    with pytest.raises(ValidationError, match="score"):
        scorer(
            task,
            MappingProxyType(
                {**evidence, "ratings": {task.primary_competency: rating}}
            ),
        )


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_scorer_rejects_preconstructed_review_models(scorer_id):
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    review = EuthymiaReview.model_validate(row["evidence"])
    copied = review.model_copy(update={"fictional_and_anonymous": 1})
    constructed = EuthymiaReview.model_construct(
        **{**row["evidence"], "fictional_and_anonymous": 1.0}
    )
    scorer = resolve_scorer(scorer_id)
    with pytest.raises(TypeError, match="must be a mapping"):
        scorer(task, review)

    review.fictional_and_anonymous = False
    for malformed in (review, copied, constructed):
        with pytest.raises(TypeError, match="must be a mapping"):
            scorer(task, malformed)
