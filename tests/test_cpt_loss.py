from pathlib import Path

import pytest

from peira.benchmarks.eval_suite import load_eval_suite
from peira.benchmarks.scorer_registry import resolve_scorer
from peira.benchmarks.scorers import ScorerError


@pytest.fixture
def suite():
    return load_eval_suite(
        Path(__file__).parent / "fixtures" / "cpt_loss_suite_v1.json"
    )


@pytest.fixture
def evidence(suite):
    # Fictional next-token losses. Strings label excluded positions.
    positions = {
        "toy:short": [1.0, "mask", 3.0, "pad", "pad"],
        "toy:long": [1.0, 1.0, "mask", 1.0, 1.0, "mask", 1.0, 1.0],
    }
    rows = {}
    for task in suite.tasks:
        case = task.case
        tokens = positions[case.example_id]
        scored = [x for x in tokens if isinstance(x, float)]
        rows[case.example_id] = {
            "dataset_release": suite.dataset_release.model_dump(),
            "dataset": "toy-cpt",
            "policy": case.metadata["cpt_loss"]["policy"].copy(),
            "next_token_positions": len(tokens),
            "masked_tokens": tokens.count("mask"),
            "padding_tokens": tokens.count("pad"),
            "summed_nll": sum(scored),
            "scored_tokens": len(scored),
        }
    return rows


def score(suite, evidence):
    return resolve_scorer(suite.tasks[0].scorer_id)(suite, evidence)


def test_golden_cpt_loss(suite, evidence):
    # The per-document means are 2 and 1. Their unweighted mean would be 1.5.
    expected = {
        "scorer_id": "cpt-loss-v1",
        "dataset_release": suite.dataset_release.model_dump(),
        "policy": {
            "tokenizer": "toy-piece",
            "tokenizer_revision": "b" * 40,
            "context_length": 8,
            "boundary_policy": "reset-per-document",
            "stride": 4,
        },
        "documents": [
            {
                "dataset": "toy-cpt",
                "example_id": "toy:short",
                "next_token_positions": 5,
                "masked_tokens": 1,
                "padding_tokens": 2,
                "summed_nll": 4.0,
                "scored_tokens": 2,
            },
            {
                "dataset": "toy-cpt",
                "example_id": "toy:long",
                "next_token_positions": 8,
                "masked_tokens": 2,
                "padding_tokens": 0,
                "summed_nll": 6.0,
                "scored_tokens": 6,
            },
        ],
        "total_nll": 10.0,
        "denominator": 8,
        "loss": 1.25,
    }
    assert score(suite, evidence) == expected
    assert score(suite, dict(reversed(evidence.items()))) == expected


@pytest.mark.parametrize(
    "key",
    ["tokenizer", "tokenizer_revision", "context_length", "boundary_policy", "stride"],
)
def test_missing_policy_pin(suite, evidence, key):
    del suite.tasks[0].case.metadata["cpt_loss"]["policy"][key]
    with pytest.raises(ScorerError, match="invalid CPT pin"):
        score(suite, evidence)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tokenizer", "other"),
        ("tokenizer_revision", "c" * 40),
        ("context_length", 16),
        ("stride", 2),
    ],
)
def test_policy_must_match_document_and_corpus(suite, evidence, key, value):
    evidence["toy:long"]["policy"][key] = value
    with pytest.raises(ScorerError, match="evidence policy"):
        score(suite, evidence)
    suite.tasks[1].case.metadata["cpt_loss"]["policy"][key] = value
    with pytest.raises(ScorerError, match="suite policy"):
        score(suite, evidence)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tokenizer", " "),
        ("tokenizer_revision", "main"),
        ("boundary_policy", "concatenate"),
        ("context_length", 0),
        ("stride", 0),
        ("stride", 8),
        ("stride", True),
    ],
)
def test_invalid_policy_even_when_matching(suite, evidence, key, value):
    for task in suite.tasks:
        task.case.metadata["cpt_loss"]["policy"][key] = value
        evidence[task.case.example_id]["policy"][key] = value
    with pytest.raises(ScorerError, match="invalid CPT pin"):
        score(suite, evidence)


@pytest.mark.parametrize(
    "value", [-1, True, "2", None, float("nan"), float("inf"), -float("inf")]
)
@pytest.mark.parametrize("field", ["summed_nll", "scored_tokens"])
def test_invalid_evidence(suite, evidence, field, value):
    evidence["toy:short"][field] = value
    with pytest.raises(ScorerError, match="invalid CPT evidence") as error:
        score(suite, evidence)
    assert error.value.dataset == "toy-cpt"
    assert error.value.example_id == "toy:short"
    assert error.value.expected and error.value.observed


@pytest.mark.parametrize(
    ("masked", "padding", "positions"), [(2, 1, 5), (1, 3, 6), (2, 2, 6)]
)
def test_stale_evidence_with_same_denominator(
    suite, evidence, masked, padding, positions
):
    pin = suite.tasks[0].case.metadata["cpt_loss"]
    pin.update(
        masked_tokens=masked, padding_tokens=padding, next_token_positions=positions
    )
    with pytest.raises(ScorerError, match="incompatible CPT position counts") as error:
        score(suite, evidence)
    assert error.value.example_id == "toy:short"


def test_duplicate_suite_id_cannot_reuse_evidence(suite, evidence):
    repeated = suite.model_copy(update={"tasks": (*suite.tasks, suite.tasks[0])})
    with pytest.raises(ScorerError, match="duplicate") as error:
        score(repeated, evidence)
    assert error.value.example_id == "toy:short"


def test_empty_suite_bypassing_loader_raises_scorer_error(suite):
    empty = suite.model_copy(update={"tasks": ()})
    scorer = resolve_scorer("cpt-loss-v1")
    with pytest.raises(ScorerError, match="at least one task") as error:
        scorer(empty, {})
    assert error.value.example_id == "corpus"
    assert error.value.observed == 0


@pytest.mark.parametrize("count", [0, 1.5, 2.0])
def test_require_exact_positive_integer_scored_count(suite, evidence, count):
    evidence["toy:short"]["scored_tokens"] = count
    with pytest.raises(ScorerError, match="invalid CPT evidence"):
        score(suite, evidence)


@pytest.mark.parametrize("count", [1, 3, 4, 5])
def test_valid_pin_with_wrong_scored_count(suite, evidence, count):
    evidence["toy:short"]["scored_tokens"] = count
    with pytest.raises(ScorerError, match="incompatible CPT scored tokens") as error:
        score(suite, evidence)
    assert (error.value.expected, error.value.observed) == (2, count)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("masked_tokens", -1),
        ("padding_tokens", True),
        ("next_token_positions", 0),
        ("next_token_positions", float("inf")),
    ],
)
def test_invalid_position_counts(suite, evidence, field, value):
    suite.tasks[0].case.metadata["cpt_loss"][field] = value
    with pytest.raises(ScorerError, match="invalid CPT pin"):
        score(suite, evidence)


@pytest.mark.parametrize("padding", [4, 5])
def test_exclusions_exhausting_positions_are_a_pin_error(suite, evidence, padding):
    # The short document has five positions, one of which is masked.
    suite.tasks[0].case.metadata["cpt_loss"]["padding_tokens"] = padding
    with pytest.raises(ScorerError, match="invalid CPT pin") as error:
        score(suite, evidence)
    assert error.value.example_id == "toy:short"
    assert "masked_tokens + padding_tokens" in error.value.observed[0]["msg"]


@pytest.mark.parametrize(
    "key",
    [
        "dataset_release",
        "policy",
        "next_token_positions",
        "masked_tokens",
        "padding_tokens",
        "summed_nll",
        "scored_tokens",
    ],
)
def test_missing_evidence_fields(suite, evidence, key):
    del evidence["toy:short"][key]
    with pytest.raises(ScorerError):
        score(suite, evidence)


def test_require_matching_release_and_exact_document_set(suite, evidence):
    with pytest.raises(ScorerError):
        score(suite, {"toy:short": evidence["toy:short"]})
    with pytest.raises(ScorerError):
        score(suite, {**evidence, "extra": evidence["toy:short"]})
    evidence["toy:short"]["dataset_release"]["revision"] = "d" * 40
    with pytest.raises(ScorerError, match="dataset release"):
        score(suite, evidence)


def test_reject_unknown_version_even_inside_suite(suite, evidence):
    with pytest.raises(ValueError, match="unknown scorer ID"):
        resolve_scorer("cpt-loss-v2")
    other = suite.tasks[1].model_copy(update={"scorer_id": "cpt-loss-v2"})
    mixed = suite.model_copy(update={"tasks": (suite.tasks[0], other)})
    with pytest.raises(ScorerError, match="incompatible CPT task"):
        score(mixed, evidence)


def test_reject_overflow_of_finite_losses(suite, evidence):
    for row in evidence.values():
        row["summed_nll"] = 1e308
    with pytest.raises(ScorerError, match="totals out of range"):
        score(suite, evidence)


@pytest.mark.parametrize(("field", "value"), [("split", "train"), ("dataset", "other")])
def test_require_same_held_out_dataset(suite, evidence, field, value):
    first, second = suite.tasks
    changed = second.case.model_copy(update={field: value})
    other = second.model_copy(update={"case": changed})
    with pytest.raises(ScorerError, match="incompatible CPT task"):
        score(suite.model_copy(update={"tasks": (first, other)}), evidence)


def test_zero_loss_is_valid_with_scored_tokens(suite, evidence):
    for row in evidence.values():
        row["summed_nll"] = 0
    assert score(suite, evidence)["loss"] == 0.0


def test_no_text_fallback(suite, evidence):
    evidence["toy:long"] = {"prediction": "hills."}
    with pytest.raises(ScorerError, match="invalid CPT evidence"):
        score(suite, evidence)
