"""Offline, token-weighted loss from already scored held-out documents."""

import math
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from benchmarks.cases import TaskKind
from benchmarks.eval_suite import DatasetRelease, EvalSuite
from benchmarks.scorers import ScorerError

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


class _Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_release: DatasetRelease
    dataset: str
    policy: _Policy
    summed_nll: float = Field(ge=0, allow_inf_nan=False)
    scored_tokens: int = Field(gt=0)


def score_cpt_loss(suite: EvalSuite, evidence: Mapping[str, dict]) -> dict:
    """Score one CPT corpus in suite order, with evidence keyed by example ID.

    Each perplexity case pins policy and position counts in metadata.cpt_loss.
    Masked and padding counts are disjoint. The producer must sum NLL in nats
    over scored next tokens only. No prompt or target text enters the metric.
    """
    dataset = suite.tasks[0].case.dataset
    ids = [task.case.example_id for task in suite.tasks]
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

    required = (CPT_LOSS_ID, TaskKind.PERPLEXITY, "held-out", dataset)
    policy = None
    documents = []
    for task in suite.tasks:
        case = task.case
        identity = {"dataset": case.dataset, "example_id": case.example_id}
        binding = (task.scorer_id, case.task, case.split, case.dataset)
        if binding != required:
            raise ScorerError(
                "incompatible CPT task", **identity, expected=required, observed=binding
            )
        try:
            pin = _DocumentPin.model_validate(case.metadata.get("cpt_loss"))
            row = _Evidence.model_validate(evidence[case.example_id])
        except ValidationError as exc:
            raise ScorerError(
                "invalid CPT pin or evidence",
                **identity,
                expected="complete policy, release, finite nonnegative NLL and valid counts",
                observed=exc.errors(
                    include_input=False, include_url=False, include_context=False
                ),
            ) from None

        if policy is None:
            policy = pin.policy
        expected_tokens = (
            pin.next_token_positions - pin.masked_tokens - pin.padding_tokens
        )
        for field, expected, observed in (
            ("dataset", dataset, row.dataset),
            ("dataset release", suite.dataset_release, row.dataset_release),
            ("suite policy", policy, pin.policy),
            ("evidence policy", pin.policy, row.policy),
            ("scored tokens", expected_tokens, row.scored_tokens),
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
                **pin.model_dump(exclude={"policy"}),
                "summed_nll": row.summed_nll,
                "scored_tokens": row.scored_tokens,
            }
        )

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
        "dataset_release": suite.dataset_release.model_dump(),
        "policy": policy.model_dump(),
        "documents": documents,
        "total_nll": total_nll,
        "denominator": denominator,
        "loss": loss,
    }
