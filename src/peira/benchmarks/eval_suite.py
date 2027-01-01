"""Offline validation for the peira.eval-suite.v1 manifest."""

import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from peira.benchmarks.cases import DatasetCase, validate_case_batch

SCHEMA_ID = "https://raw.githubusercontent.com/rmems/peira/main/schemas/eval-suite.v1.json"


class _ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


# Use a shared character class for Python strip() and ECMAScript validators.
_WHITESPACE = r"\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
_NO_LINE_BREAKS = {"not": {"pattern": '[\\r\\n]'}}
_NONBLANK = {"pattern": f"[^{_WHITESPACE}]"}
_OWNER = r"[A-Za-z0-9]([A-Za-z0-9-]*[A-Za-z0-9])?"
_SEGMENT = r"([A-Za-z0-9_-][A-Za-z0-9_.-]*|\.[A-Za-z0-9_-][A-Za-z0-9_.-]*|\.\.[A-Za-z0-9_.-]+)"


class DatasetRelease(_ContractModel):
    repository: str = Field(
        pattern=rf"^https://github\.com/{_OWNER}/{_SEGMENT}$", json_schema_extra=_NO_LINE_BREAKS
    )
    revision: str = Field(pattern=r"^[0-9a-f]{40}$", min_length=40, max_length=40)
    source_path: str = Field(
        pattern=rf"^{_SEGMENT}(/{_SEGMENT})*$", json_schema_extra=_NO_LINE_BREAKS
    )


class SuiteTask(_ContractModel):
    scorer_id: str = Field(
        pattern=r"^[a-z][a-z0-9]*(-[a-z0-9]+)*-v[1-9][0-9]*$",
        json_schema_extra=_NO_LINE_BREAKS,
    )
    case: DatasetCase = Field(
        json_schema_extra={
            "properties": dict.fromkeys(("example_id", "dataset", "split", "prompt"), _NONBLANK),
            "if": {"properties": {"task": {"const": "classification"}}},
            "then": {
                "required": ["choices", "answer_index"],
                "properties": {
                    "choices": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "string", **_NONBLANK},
                    },
                    "answer_index": {"type": "integer", "minimum": 0},
                    "expected": {"anyOf": [{"type": "null"}, {"pattern": f"^[{_WHITESPACE}]*$"}]},
                },
            },
            "else": {
                "required": ["expected"],
                "properties": {
                    "expected": {"type": "string", **_NONBLANK},
                    "choices": {"type": "null"},
                    "answer_index": {"type": "null"},
                },
            },
        }
    )


class PairedTest(_ContractModel):
    method: Literal["mcnemar"]
    alpha: float = Field(gt=0, lt=1, allow_inf_nan=False)


class GateThresholds(_ContractModel):
    min_pass_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_regressions: int = Field(ge=0)
    paired_test: PairedTest


class EvalSuite(_ContractModel):
    model_config = ConfigDict(json_schema_extra={"$id": SCHEMA_ID})

    schema_version: Literal["peira.eval-suite.v1"]
    dataset_release: DatasetRelease
    tasks: tuple[SuiteTask, ...] = Field(min_length=1)
    gate_thresholds: GateThresholds

    @model_validator(mode="after")
    def _validate_task_ids(self) -> Self:
        validate_case_batch(task.case for task in self.tasks)
        return self


def load_eval_suite(path: Path) -> EvalSuite:
    """Load a local JSON manifest without opening the pinned dataset."""
    raw = path.read_text(encoding="utf-8")
    try:
        manifest = json.loads(
            raw,
            object_pairs_hook=_unique_members,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("manifest JSON is too deeply nested") from exc
    suite = EvalSuite.model_validate_json(raw, strict=True)
    _check_threshold_precision(manifest, suite.gate_thresholds)
    return suite


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members: dict[str, object] = {}
    for name, value in pairs:
        if name in members:
            raise ValueError(f"duplicate JSON member: {name!r}")
        members[name] = value
    return members


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON numeric constant: {value}")


def _finite_float(value: str) -> Decimal:
    if not math.isfinite(float(value)):
        raise ValueError(f"JSON number is outside the finite float range: {value}")
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"JSON number is outside the supported decimal range: {value}") from exc


def _check_threshold_precision(manifest: dict, gate: GateThresholds) -> None:
    thresholds = manifest["gate_thresholds"]
    fields = (
        ("min_pass_rate", thresholds["min_pass_rate"], gate.min_pass_rate),
        ("paired_test.alpha", thresholds["paired_test"]["alpha"], gate.paired_test.alpha),
    )
    for name, original, parsed in fields:
        if original != Decimal(str(parsed)):
            raise ValueError(f"{name} loses precision when converted to a float")
