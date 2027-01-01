"""Offline, token-weighted loss from already scored held-out documents."""

import math
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from peira.benchmarks.cases import DatasetCaseError, TaskKind, validate_case_batch
from peira.benchmarks.eval_suite import DatasetRelease, EvalSuite, SuiteTask
from peira.benchmarks.scorers import ScorerError

CPT_LOSS_ID = "cpt-loss-v1"


class _Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tokenizer: str = Field(pattern=r"^\S+$")
    tokenizer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    context_length: int = Field(ge=2)
    boundary_policy: Literal["reset-per-document"]
    stride: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_stride(self) -> Self:
        if self.stride >= self.context_length:
            raise ValueError("stride must leave context for the next token")
        return self


class _DocumentPin(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    policy: _Policy
    next_token_positions: int = Field(gt=0)
    masked_tokens: int = Field(ge=0)
    padding_tokens: int = Field(ge=0)

    @property
    def expected_tokens(self) -> int:
        return self.next_token_positions - self.masked_tokens - self.padding_tokens

    @property
    def position_counts(self) -> dict[str, int]:
        return {
            "next_token_positions": self.next_token_positions,
            "masked_tokens": self.masked_tokens,
            "padding_tokens": self.padding_tokens,
        }

    @model_validator(mode="after")
    def _check_counts(self) -> Self:
        if self.expected_tokens <= 0:
            raise ValueError(
                "masked_tokens + padding_tokens must be less than next_token_positions"
            )
        return self


class _Evidence(_DocumentPin):
    dataset_release: DatasetRelease
    dataset: str
    summed_nll: float = Field(ge=0, allow_inf_nan=False)
    scored_tokens: int = Field(gt=0)


def _validate_document_ids(suite: EvalSuite, evidence: Mapping[str, dict]) -> str:
    if not suite.tasks:
        raise ScorerError(
            "CPT suite requires at least one task",
            example_id="corpus",
            expected="positive task count",
            observed=0,
        )
    dataset = suite.tasks[0].case.dataset
    try:
        cases = validate_case_batch(task.case for task in suite.tasks)
    except DatasetCaseError as exc:
        raise ScorerError(
            "duplicate CPT example ID",
            dataset=exc.dataset,
            example_id=exc.example_id,
            expected=exc.expected,
            observed=exc.observed,
        ) from exc
    ids = [case.example_id for case in cases]
    if not isinstance(evidence, Mapping) or set(evidence) != set(ids):
        raise ScorerError(
            "CPT evidence must match the suite document IDs",
            dataset=dataset,
            example_id="corpus",
            expected=ids,
            observed=list(evidence)
            if isinstance(evidence, Mapping)
            else type(evidence).__name__,
        )
    return dataset


def _read_document(
    task: SuiteTask, dataset: str, evidence: Mapping[str, dict]
) -> tuple[_DocumentPin, _Evidence]:
    case = task.case
    identity = {"dataset": case.dataset, "example_id": case.example_id}
    required = (CPT_LOSS_ID, TaskKind.PERPLEXITY, "held-out", dataset)
    binding = (task.scorer_id, case.task, case.split, case.dataset)
    if binding != required:
        raise ScorerError(
            "incompatible CPT task", **identity, expected=required, observed=binding
        )
    try:
        pin = _DocumentPin.model_validate(case.metadata.get("cpt_loss"))
    except ValidationError as exc:
        raise ScorerError(
            "invalid CPT pin",
            **identity,
            expected="complete policy and at least one scored next token",
            observed=exc.errors(
                include_input=False, include_url=False, include_context=False
            ),
        ) from None
    try:
        row = _Evidence.model_validate(evidence[case.example_id])
    except ValidationError as exc:
        raise ScorerError(
            "invalid CPT evidence",
            **identity,
            expected="complete policy, release, finite nonnegative NLL and valid counts",
            observed=exc.errors(
                include_input=False, include_url=False, include_context=False
            ),
        ) from None
    return pin, row


def _aggregate(
    dataset: str, release: DatasetRelease, policy: _Policy, documents: list[dict]
) -> dict:
    denominator = sum(doc["scored_tokens"] for doc in documents)
    try:
        total_nll = math.fsum(doc["summed_nll"] for doc in documents)
        loss = total_nll / denominator
    except OverflowError as exc:
        raise ScorerError(
            "CPT totals out of range",
            dataset=dataset,
            example_id="corpus",
            expected="finite totals",
            observed=str(exc),
        ) from exc
    return {
        "scorer_id": CPT_LOSS_ID,
        "dataset_release": release.model_dump(),
        "policy": policy.model_dump(),
        "documents": documents,
        "total_nll": total_nll,
        "denominator": denominator,
        "loss": loss,
    }


def score_cpt_loss(suite: EvalSuite, evidence: Mapping[str, dict]) -> dict:
    """Score one CPT corpus in suite order, with evidence keyed by example ID.

    Each perplexity case pins policy and position counts in metadata.cpt_loss.
    Each evidence row records that same policy and all three position counts.
    Masked and padding counts are disjoint. The producer must sum NLL in nats
    over scored next tokens only. No prompt or target text enters the metric.
    """
    dataset = _validate_document_ids(suite, evidence)
    policy = None
    documents = []
    for task in suite.tasks:
        case = task.case
        identity = {"dataset": case.dataset, "example_id": case.example_id}
        pin, row = _read_document(task, dataset, evidence)
        if policy is None:
            policy = pin.policy
        for field, expected, observed in (
            ("dataset", dataset, row.dataset),
            ("dataset release", suite.dataset_release, row.dataset_release),
            ("suite policy", policy, pin.policy),
            ("evidence policy", pin.policy, row.policy),
            ("position counts", pin.position_counts, row.position_counts),
            ("scored tokens", pin.expected_tokens, row.scored_tokens),
        ):
            if observed != expected:
                raise ScorerError(
                    f"incompatible CPT {field}",
                    **identity,
                    expected=expected,
                    observed=observed,
                )
        documents.append(
            {
                **identity,
                **row.position_counts,
                "summed_nll": row.summed_nll,
                "scored_tokens": row.scored_tokens,
            }
        )
    return _aggregate(dataset, suite.dataset_release, policy, documents)
