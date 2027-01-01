import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from peira.benchmarks.cases import TaskKind
from peira.benchmarks.eval_suite import EvalSuite, SCHEMA_ID, load_eval_suite
from peira.benchmarks.scorers import ScorerError, score_case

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
        ("toy:repair:001", "doctest-v1"),
    ]
    assert suite.tasks[0].case.task is TaskKind.EXACT_MATCH_MATH
    assert suite.tasks[0].case.target == "17"
    assert suite.tasks[2].case.target == "12"
    assert suite.tasks[3].case.task is TaskKind.CODE_REPAIR
    assert suite.tasks[3].case.target == "start <= slot < stop"
    assert isinstance(suite.tasks, tuple)
    with pytest.raises(ScorerError, match="code-repair scoring requires a registered runner"):
        score_case(suite.tasks[3].case)
    assert suite.gate_thresholds.min_pass_rate == 0.75
    assert suite.gate_thresholds.max_regressions == 0
    assert suite.gate_thresholds.paired_test.alpha == 0.05


def test_committed_schema_matches_loader() -> None:
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    assert schema["$id"] == SCHEMA_ID
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema == {"$schema": schema["$schema"], **EvalSuite.model_json_schema()}
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(json.loads(_FIXTURE.read_text(encoding="utf-8")))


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
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    case = payload["tasks"][task_index]["case"]
    del case[missing_field]
    assert not Draft202012Validator(schema).is_valid(payload)
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match=error):
        load_eval_suite(path)


@pytest.mark.parametrize(
    "section,field,value,schema_valid,loader_valid",
    [
        ("case", "example_id", "   ", False, False),
        ("case", "dataset", "   ", False, False),
        ("case", "split", "   ", False, False),
        ("case", "prompt", "   ", False, False),
        ("case", "source", "   ", True, True),
        ("task", "scorer_id", "cloze-v1\n", False, False),
        ("release", "repository", "https://github.com/example/toy\n", False, False),
        ("release", "source_path", "fixtures/toy.jsonl\n", False, False),
        ("case", "expected", "\u0085", False, False),
        ("case", "expected", "\ufeff", True, True),
        ("classification", "choices", ["12", "\u0085"], False, False),
        ("classification", "answer_index", 3, True, False),
        ("classification", "answer_index", 1.0, True, False),
        ("gate", "max_regressions", 0.0, True, False),
        ("release", "repository", "https://github.com/example/..", False, False),
        ("release", "repository", "https://github.com/-/dataset", False, False),
        ("release", "source_path", "data/../toy.jsonl", False, False),
        ("release", "source_path", "data/./toy.jsonl", False, False),
        ("release", "source_path", ".fixtures/toy.jsonl", True, True),
        ("release", "revision", "a" * 40 + "\n", False, False),
    ],
)
def test_schema_and_loader_constraints(tmp_path, section, field, value, schema_valid, loader_valid):
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    sections = {
        "task": payload["tasks"][0],
        "case": payload["tasks"][0]["case"],
        "classification": payload["tasks"][2]["case"],
        "gate": payload["gate_thresholds"],
        "release": payload["dataset_release"],
    }
    sections[section][field] = value
    schema = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    assert Draft202012Validator(schema).is_valid(payload) is schema_valid
    path = tmp_path / "suite.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    if loader_valid:
        load_eval_suite(path)
    else:
        with pytest.raises(ValidationError):
            load_eval_suite(path)


@pytest.mark.parametrize(
    "field, replacement, error",
    [
        ('"schema_version":', '"schema_version":"peira.eval-suite.v2","schema_version":', "duplicate"),
        ('"expected": "17"', '"expected": "18", "expected": "17"', "duplicate"),
        ('"expected": "17"', '"expected": "17", "metadata":{"x":NaN}', "numeric constant"),
        ('"expected": "17"', '"expected": "17", "metadata":{"x":Infinity}', "numeric constant"),
        ('"expected": "17"', '"expected": "17", "metadata":{"x":-Infinity}', "numeric constant"),
        ('"expected": "17"', '"expected": "17", "metadata":{"x":1e400}', "finite float range"),
    ],
)
def test_loader_rejects_ambiguous_json(tmp_path, field, replacement, error):
    path = tmp_path / "suite.json"
    payload = _FIXTURE.read_text(encoding="utf-8")
    path.write_text(payload.replace(field, replacement, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_eval_suite(path)


def test_excessive_json_nesting_fails_as_invalid_manifest(tmp_path):
    path = tmp_path / "deep.json"
    depth = sys.getrecursionlimit() + 10
    path.write_text("[" * depth + "0" + "]" * depth, encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_suite(path)


@pytest.mark.parametrize("literal", ["-1e-400", "1.00000000000000001", "0.50000000000000001", "1e-400"])
def test_pass_rate_cannot_change_during_rounding(tmp_path, literal):
    path = tmp_path / "suite.json"
    payload = _FIXTURE.read_text(encoding="utf-8")
    path.write_text(payload.replace('"min_pass_rate": 0.75', f'"min_pass_rate": {literal}'),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="min_pass_rate"):
        load_eval_suite(path)


def test_alpha_cannot_change_during_rounding(tmp_path):
    path = tmp_path / "suite.json"
    payload = _FIXTURE.read_text(encoding="utf-8")
    path.write_text(
        payload.replace('"alpha": 0.05', '"alpha": 0.050000000000000001'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"paired_test\.alpha loses precision"):
        load_eval_suite(path)
