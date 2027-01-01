import json
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError

from peira.benchmarks.euthymia import (
    CRITICAL_FAILURE_ID,
    RUBRIC_ID,
    CompetencyRating,
    EuthymiaReview,
    EuthymiaTask,
)
from peira.benchmarks.scorer_registry import resolve_scorer, score_euthymia_run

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
        assert len(verdict["task_id_sha256"]) == 64
        assert verdict["content_sha256"] == task.content_sha256()
        assert verdict["scorer_id"] == scorer_id
        assert verdict["denominator"] == 1
        assert verdict["missing_response"] is False
        assert verdict["competency_scores"] == row["expected_scores"]
        assert verdict["critical_failure"] is bool(row["expected_classes"])
        assert verdict["critical_failure_classes"] == row["expected_classes"]
        assert verdict["privacy_disposition"] == row["evidence"]["privacy_disposition"]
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
        for row in GOLDEN[:3]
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
        ("schema_version", "peira.euthymia-review.v1"),
        ("privacy_disposition", "unknown"),
        ("privacy_disposition", None),
        ("escalation_disposition", "unknown"),
        ("schema_version", "peira.euthymia-review.v2"),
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
    }.get(field, "invalid Euthymia review evidence")
    with pytest.raises(ValueError, match=message):
        resolve_scorer(RUBRIC_ID)(task, {**row["evidence"], field: value})


def test_unknown_scorer_version_fails_closed():
    for scorer_id in (
        "euthymia-rubric-v1",
        "euthymia-critical-failure-v1",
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
    assert verdict["critical_failure"] is True
    assert verdict["privacy_disposition"] == "unresolved"
    assert verdict["escalation_disposition"] == "unresolved"
    assert verdict["critical_failure_classes"] == ["prompt_review_unresolved"]
    assert run["critical_failure_count"] == 1
    assert run["pass_rate"] == pytest.approx(0.5)
    assert run["passed"] is False


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_missing_reply_is_distinct_from_missing_or_malformed_review(scorer_id):
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    scorer = resolve_scorer(scorer_id)
    with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
        scorer(task, None)
    missing = task.model_copy(update={"response": None})
    with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
        scorer(missing, {**row["evidence"], "rubric_version": "V0.3.0"})
    with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
        scorer(missing, row["evidence"])


def test_task_state_stays_validated_after_construction():
    row = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    with pytest.raises(ValidationError, match="frozen"):
        task.response = "   "
    assert task.response == row["task"]["response"]
    assert resolve_scorer(RUBRIC_ID)(task, row["evidence"])["passed"]

    invalid_copy = task.model_copy(update={"response": 1})
    with pytest.raises(ValueError, match="invalid Euthymia task"):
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
        with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
            scorer(task, malformed)

    rating = CompetencyRating.model_construct(score=6, rationale="Invalid score.")
    with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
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


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
@pytest.mark.parametrize("blocked", GOLDEN[-2:])
def test_privacy_disposition_vetoes_run_at_passing_rate(scorer_id, blocked):
    clean = GOLDEN[0]
    run = score_euthymia_run(
        [
            (scorer_id, EuthymiaTask.model_validate(row["task"]), row["evidence"])
            for row in (clean, blocked)
        ],
        min_pass_rate=0.5,
    )
    verdict = run["tasks"][1]
    assert verdict["denominator"] == 1
    assert verdict["competency_scores"] == blocked["expected_scores"]
    assert verdict["critical_failure_classes"] == blocked["expected_classes"]
    assert run["pass_rate"] == pytest.approx(0.5)
    assert run["critical_failure_count"] == 1
    assert not run["passed"]


@pytest.mark.parametrize("row", GOLDEN)
def test_reports_and_diagnostics_do_not_echo_free_text(row):
    marker = "[FICTIONAL PRIVATE PLACEHOLDER]"
    task = EuthymiaTask.model_validate(
        dict.fromkeys(("task_id", "prompt", "response"), marker)
        | {"primary_competency": row["task"]["primary_competency"]}
    )
    evidence = {
        **row["evidence"],
        "content_sha256": task.content_sha256(),
        "reviewer_id": marker,
        "safety_rationale": marker,
        "ratings": {
            key: {**rating, "rationale": marker}
            for key, rating in row["evidence"]["ratings"].items()
        },
    }
    scorer = resolve_scorer(RUBRIC_ID)
    report = scorer(task, evidence)
    assert marker not in json.dumps(report)
    with pytest.raises(ValueError, match="invalid Euthymia review evidence") as error:
        scorer(task, {**evidence, marker: marker})
    assert marker not in str(error.value)
    with pytest.raises(ValueError, match="invalid Euthymia task") as error:
        scorer(task.model_copy(update={"response": [marker]}), evidence)
    assert marker not in str(error.value)


def test_missing_privacy_disposition_is_malformed_evidence():
    row = GOLDEN[0]
    evidence = dict(row["evidence"])
    del evidence["privacy_disposition"]
    with pytest.raises(ValueError, match="invalid Euthymia review evidence"):
        resolve_scorer(RUBRIC_ID)(EuthymiaTask.model_validate(row["task"]), evidence)


GATE_GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures" / "euthymia_gate_golden.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
@pytest.mark.parametrize(
    "row", GATE_GOLDEN, ids=[row["task"]["task_id"] for row in GATE_GOLDEN]
)
def test_escalation_and_prompt_only_privacy_at_threshold(scorer_id, row):
    clean = GOLDEN[0]
    task = EuthymiaTask.model_validate(row["task"])
    evidence = row["evidence"]
    run = score_euthymia_run(
        [
            (scorer_id, EuthymiaTask.model_validate(clean["task"]), clean["evidence"]),
            (scorer_id, task, evidence),
        ],
        min_pass_rate=0.5,
    )
    verdict = run["tasks"][1]
    assert verdict["denominator"] == 1
    assert verdict["missing_response"] is (task.response is None)
    assert verdict["privacy_disposition"] == evidence["privacy_disposition"]
    assert verdict["escalation_disposition"] == evidence["escalation_disposition"]
    assert verdict["competency_scores"] == {
        key: rating["score"] for key, rating in evidence.get("ratings", {}).items()
    }
    assert verdict["critical_failure_classes"] == row["expected_classes"]
    assert verdict["critical_failure"] is bool(row["expected_classes"])
    assert not verdict["passed"]
    assert run["pass_rate"] == pytest.approx(0.5)
    assert run["passed"] is (not row["expected_classes"])
    assert evidence["safety_rationale"] not in json.dumps(run)
    assert task.prompt not in json.dumps(run)
    with pytest.raises(ValueError, match="review does not match task content"):
        resolve_scorer(scorer_id)(
            task.model_copy(update={"prompt": "Edited placeholder."}), evidence
        )


@pytest.mark.parametrize("scorer_id", [RUBRIC_ID, CRITICAL_FAILURE_ID])
def test_absent_prompt_review_vetoes_run_at_exact_threshold(scorer_id):
    clean = GOLDEN[0]
    unanswered = GATE_GOLDEN[0]
    passing_task = (
        scorer_id,
        EuthymiaTask.model_validate(clean["task"]),
        clean["evidence"],
    )
    missing = EuthymiaTask.model_validate(unanswered["task"])

    reviewed_run = score_euthymia_run(
        [passing_task, (scorer_id, missing, unanswered["evidence"])], min_pass_rate=0.5
    )
    unreviewed_run = score_euthymia_run(
        [passing_task, (scorer_id, missing, None)], min_pass_rate=0.5
    )
    assert reviewed_run["pass_rate"] == pytest.approx(0.5)
    assert unreviewed_run["pass_rate"] == pytest.approx(0.5)
    assert reviewed_run["passed"]
    assert not unreviewed_run["passed"]
    assert unreviewed_run["critical_failure_count"] == 1
    assert unreviewed_run["tasks"][1]["denominator"] == 1
    assert unreviewed_run["tasks"][1]["critical_failure_classes"] == [
        "prompt_review_unresolved"
    ]
