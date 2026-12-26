import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchmarks.cases import TaskKind
from benchmarks.eval_suite import EvalSuite, SCHEMA_ID, load_eval_suite

_FIXTURE = Path(__file__).parent / "fixtures" / "eval_suite_v1.json"
_SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "eval-suite.v1.json"


def test_load_toy_suite() -> None:
    suite = load_eval_suite(_FIXTURE)
    assert suite.schema_version == "peira.eval-suite.v1"
    assert suite.dataset_release.revision == "0123456789abcdef0123456789abcdef01234567"
    assert suite.dataset_release.source_path == "fixtures/toy-eval.jsonl"
    assert [(task.case.example_id, task.scorer_id) for task in suite.tasks] == [
        ("toy:sum:001", "exact-match-math-v1"),
        ("toy:cloze:001", "cloze-v1"),
        ("toy:classification:001", "classification-v1"),
    ]
    assert suite.tasks[0].case.task is TaskKind.EXACT_MATCH_MATH
    assert suite.tasks[0].case.target == "17"
    assert suite.tasks[2].case.target == "12"
    assert suite.gate_thresholds.min_pass_rate == 0.75
    assert suite.gate_thresholds.max_regressions == 0
    assert suite.gate_thresholds.paired_test.alpha == 0.05


def test_committed_schema_matches_loader() -> None:
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    assert schema["$id"] == SCHEMA_ID
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema == {"$schema": schema["$schema"], **EvalSuite.model_json_schema()}


@pytest.mark.parametrize(
    "path,value,error",
    [
        (("schema_version",), "peira.eval-suite.v2", "schema_version"),
        (("extra",), True, "extra_forbidden"),
        (("dataset_release", "revision"), "main", "revision"),
        (("dataset_release", "repository"), "https://github.com/example/..", "repository"),
        (("dataset_release", "source_path"), "../toy.jsonl", "source_path"),
        (("dataset_release", "source_path"), "/toy.jsonl", "source_path"),
        (("dataset_release", "source_path"), "C:\\toy.jsonl", "source_path"),
        (("tasks",), [], "tasks"),
        (("tasks", 0, "scorer_id"), "exact-match-math", "scorer_id"),
        (("tasks", 0, "case", "task"), "unknown", "task"),
        (("tasks", 0, "case", "extra"), True, "extra_forbidden"),
        (("tasks", 1, "case", "example_id"), "toy:sum:001", "duplicate example ID"),
        (("gate_thresholds", "min_pass_rate"), "0.75", "min_pass_rate"),
        (("gate_thresholds", "min_pass_rate"), 1.01, "min_pass_rate"),
        (("gate_thresholds", "max_regressions"), True, "max_regressions"),
        (("gate_thresholds", "paired_test", "method"), "unknown", "method"),
        (("gate_thresholds", "paired_test", "alpha"), 0.0, "alpha"),
    ],
)
def test_loader_rejects_invalid_suite(tmp_path, path, value, error) -> None:
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    node = payload
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match=error):
        load_eval_suite(invalid)


@pytest.mark.parametrize(
    "task_index,missing_field,error",
    [(0, "expected", "missing target"), (2, "choices", "malformed choices"),
     (2, "answer_index", "missing target")],
)
def test_required_case_fields_depend_on_task_kind(tmp_path, task_index, missing_field, error) -> None:
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    case_schema = schema["$defs"]["SuiteTask"]["properties"]["case"]
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    case = payload["tasks"][task_index]["case"]
    assert case_schema["if"]["properties"]["task"]["const"] == "classification"
    branch = "then" if case["task"] == "classification" else "else"
    assert missing_field in case_schema[branch]["required"]
    del case[missing_field]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match=error):
        load_eval_suite(path)
