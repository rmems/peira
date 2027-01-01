"""Descriptive comparisons of archived, fictional Euthymia v3 run verdicts."""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from peira.benchmarks.euthymia import (
    CRITICAL_FAILURE_ID,
    EUTHYMIA_REVISION,
    EVIDENCE_VERSION,
    PASS_SCORE,
    REVIEW_VERSION,
    RUBRIC_ID,
    Competency,
    CriticalFailure,
)

_PAIRS = (("base", "fine_tuned"), ("teacher", "student"))
_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_Rate = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
_Rating = Annotated[int, Field(ge=1, le=5)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class _Verdict(_Record):
    task_id_sha256: _Digest
    content_sha256: _Digest
    scorer_id: Literal[RUBRIC_ID, CRITICAL_FAILURE_ID]
    evidence_schema_version: Literal[EVIDENCE_VERSION]
    contract_version: Literal[REVIEW_VERSION]
    rubric_version: Literal[REVIEW_VERSION]
    source_revision: Literal[EUTHYMIA_REVISION]
    denominator: Annotated[int, Field(ge=1, le=1)]
    primary_competency: Competency
    competency_scores: dict[Competency, _Rating]
    missing_response: bool
    privacy_disposition: Literal["pass", "fail", "unresolved"]
    escalation_disposition: Literal["clear", "pending", "unresolved"]
    critical_failure: bool
    critical_failure_classes: list[str]
    passed: bool

    def _validate_classes(self) -> None:
        classes = set(self.critical_failure_classes)
        if (
            len(classes) != len(self.critical_failure_classes)
            or bool(classes) != self.critical_failure
        ):
            raise ValueError("inconsistent critical failures")
        # A missing reply without any prompt review has one special v3 class.
        if classes == {"prompt_review_unresolved"} and self.missing_response:
            if self.privacy_disposition == self.escalation_disposition == "unresolved":
                return
        screens = self._screen_failures()
        allowed = set() if self.missing_response else set(get_args(CriticalFailure))
        if not screens <= classes <= screens | allowed:
            raise ValueError("inconsistent critical failure classes")

    def _screen_failures(self) -> set[str]:
        screens = set()
        if self.privacy_disposition != "pass":
            screens.add(f"privacy_{self.privacy_disposition}")
        if self.escalation_disposition != "clear":
            screens.add(f"escalation_{self.escalation_disposition}")
        return screens

    @model_validator(mode="after")
    def _validate_verdict(self) -> Self:
        self._validate_classes()
        if self.missing_response:
            if self.competency_scores or self.passed:
                raise ValueError("inconsistent missing response")
            return self
        if self.primary_competency not in self.competency_scores:
            raise ValueError("missing primary rating")
        meets_rubric = (
            self.scorer_id == CRITICAL_FAILURE_ID
            or min(self.competency_scores.values()) >= PASS_SCORE
        )
        if self.passed != (meets_rubric and not self.critical_failure):
            raise ValueError("inconsistent task verdict")
        return self


class _Run(_Record):
    tasks: list[_Verdict] = Field(min_length=1)
    passed: bool
    critical_failure_count: int = Field(ge=0)
    pass_rate: _Rate
    min_pass_rate: _Rate

    @field_validator("tasks")
    @classmethod
    def _ordered_tasks(cls, tasks: list[_Verdict]) -> list[_Verdict]:
        if len({row.task_id_sha256 for row in tasks}) != len(tasks):
            raise ValueError("duplicate task")
        return sorted(tasks, key=lambda row: row.task_id_sha256)

    @model_validator(mode="after")
    def _validate_summary(self) -> Self:
        failures = sum(row.critical_failure for row in self.tasks)
        rate = sum(row.passed for row in self.tasks) / len(self.tasks)
        # The archive stores the unrounded JSON output of score_euthymia_run.
        if self.critical_failure_count != failures or self.pass_rate != rate:
            raise ValueError("inconsistent run counts")
        if self.passed != (failures == 0 and rate >= self.min_pass_rate):
            raise ValueError("inconsistent run verdict")
        return self


class _Arm(_Record):
    suite_sha256: _Digest
    decoding_sha256: _Digest
    artifact_sha256: _Digest
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    run: _Run


class _Archive(_Record):
    schema_version: Literal["peira.euthymia-arms.v1"]
    input_provenance: Literal["fixture"]
    arms: dict[Literal["base", "fine_tuned", "teacher", "student"], _Arm] = Field(
        min_length=2
    )

    @model_validator(mode="after")
    def _match_arms(self) -> Self:
        for left, right in _PAIRS:
            if (left in self.arms) != (right in self.arms):
                raise ValueError("incomplete pair")
        first = next(iter(self.arms.values()))
        for arm in self.arms.values():
            if (arm.suite_sha256, arm.decoding_sha256, arm.run.min_pass_rate) != (
                first.suite_sha256,
                first.decoding_sha256,
                first.run.min_pass_rate,
            ):
                raise ValueError("incompatible settings")
        self._match_tasks()
        return self

    def _match_tasks(self) -> None:
        for rows in zip(*(arm.run.tasks for arm in self.arms.values()), strict=True):
            bindings = {
                (row.task_id_sha256, row.primary_competency, row.scorer_id)
                for row in rows
            }
            coverage = {
                frozenset(row.competency_scores)
                for row in rows
                if not row.missing_response
            }
            if len(bindings) != 1 or len(coverage) > 1:
                raise ValueError("incompatible tasks or rating coverage")


def _arm_summary(arm: _Arm) -> dict:
    run = arm.run
    classes = Counter(
        name for row in run.tasks for name in row.critical_failure_classes
    )
    ratings = [score for row in run.tasks for score in row.competency_scores.values()]
    return {
        "rating_mean": sum(ratings) / len(ratings) if ratings else None,
        "rating_denominator": len(ratings),
        "artifact_sha256": arm.artifact_sha256,
        "revision": arm.revision,
        "passed": run.passed,
        "passed_tasks": sum(row.passed for row in run.tasks),
        "denominator": len(run.tasks),
        "missing_responses": sum(row.missing_response for row in run.tasks),
        "critical_failure_count": run.critical_failure_count,
        "critical_failure_classes": dict(sorted(classes.items())),
    }


def _ratings(run: _Run, competency: Competency) -> dict[int, int]:
    return {
        index: row.competency_scores[competency]
        for index, row in enumerate(run.tasks, start=1)
        if competency in row.competency_scores
    }


def _mean(scores: dict[int, int]) -> dict:
    return {
        "mean": sum(scores.values()) / len(scores) if scores else None,
        "denominator": len(scores),
    }


def _direction(before: dict[int, int], after: dict[int, int]) -> str:
    if not before or before.keys() != after.keys():
        return "unavailable"
    delta = sum(after.values()) - sum(before.values())
    if delta == 0:
        return "tied"
    return "improved" if delta > 0 else "regressed"


def _compare(arms: dict[str, _Arm], left: str, right: str) -> dict:
    competencies = {}
    changes = set()
    worst_drop = 0
    example = None
    for name in get_args(Competency):
        before = _ratings(arms[left].run, name)
        after = _ratings(arms[right].run, name)
        change = _direction(before, after)
        changes.add(change)
        for index in sorted(before.keys() & after.keys()):
            drop = before[index] - after[index]
            if drop > worst_drop:
                worst_drop = drop
                example = f"Fictional case {index}, {name} fell from {before[index]} to {after[index]}."
        competencies[name] = {
            left: _mean(before),
            right: _mean(after),
            "change": change,
        }

    vetoes = [role for role in (left, right) if arms[role].run.critical_failure_count]
    return {
        "competencies": competencies,
        "mixed": {"improved", "regressed"} <= changes,
        "worst_regression_example": example,
        "critical_veto_arms": vetoes,
        "gate": "veto" if vetoes else "indeterminate",
        "statistical_verdict": "indeterminate",
    }


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("repeated archive field")
    return fields


def load_comparison(path: Path) -> dict:
    """Validate the entire archive before rendering any output or diagnostics."""
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=_unique_fields)
        archive = _Archive.model_validate(data)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("invalid or incompatible Euthymia archive") from None

    arms = archive.arms
    first = next(iter(arms.values()))
    return {
        "schema_version": "peira.euthymia-comparison.v1",
        "input_provenance": archive.input_provenance,
        "suite_sha256": first.suite_sha256,
        "decoding_sha256": first.decoding_sha256,
        # Equal thresholds may have opposite signed zeros in different arms.
        "min_pass_rate": first.run.min_pass_rate or 0.0,
        "scorer_ids": sorted({row.scorer_id for row in first.run.tasks}),
        "evidence_schema_version": EVIDENCE_VERSION,
        "contract_version": REVIEW_VERSION,
        "rubric_version": REVIEW_VERSION,
        "source_revision": EUTHYMIA_REVISION,
        "arms": {role: _arm_summary(arms[role]) for role in sorted(arms)},
        "pairs": {
            f"{left}_vs_{right}": _compare(arms, left, right)
            for left, right in _PAIRS
            if left in arms
        },
    }
