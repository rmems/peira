"""Offline validation for the peira.eval-suite.v1 manifest."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from benchmarks.cases import DatasetCase, validate_case_batch

SCHEMA_ID = "https://raw.githubusercontent.com/rmems/peira/main/schemas/eval-suite.v1.json"


class _ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class DatasetRelease(_ContractModel):
    repository: str = Field(pattern=r"^https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    source_path: str = Field(pattern=r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")

    @field_validator("source_path")
    @classmethod
    def _reject_path_traversal(cls, value: str) -> str:
        if {".", ".."}.intersection(value.split("/")):
            raise ValueError("source_path must be a canonical repository-relative path")
        return value

    @field_validator("repository")
    @classmethod
    def _reject_dot_repository(cls, value: str) -> str:
        if value.rsplit("/", 1)[1] in {".", ".."}:
            raise ValueError("repository must name a GitHub repository")
        return value


class SuiteTask(_ContractModel):
    scorer_id: str = Field(pattern=r"^[a-z][a-z0-9]*(-[a-z0-9]+)*-v[1-9][0-9]*$")
    case: DatasetCase = Field(
        json_schema_extra={
            "if": {"properties": {"task": {"const": "classification"}}},
            "then": {
                "required": ["choices", "answer_index"],
                "properties": {
                    "choices": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "string", "pattern": r"\S"},
                    },
                    "answer_index": {"type": "integer", "minimum": 0},
                    "expected": {"anyOf": [{"type": "null"}, {"pattern": r"^\s*$"}]},
                },
            },
            "else": {
                "required": ["expected"],
                "properties": {
                    "expected": {"type": "string", "pattern": r"\S"},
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
    tasks: list[SuiteTask] = Field(min_length=1)
    gate_thresholds: GateThresholds

    @model_validator(mode="after")
    def _validate_task_ids(self) -> Self:
        validate_case_batch(task.case for task in self.tasks)
        return self


def load_eval_suite(path: Path) -> EvalSuite:
    """Load a local JSON manifest without opening the pinned dataset."""
    return EvalSuite.model_validate_json(path.read_bytes(), strict=True)
