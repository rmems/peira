"""Resolve implemented scoring bindings by exact version."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

from peira.benchmarks.cpt_loss import CPT_LOSS_ID, score_cpt_loss
from peira.benchmarks.euthymia import (
    CRITICAL_FAILURE_ID,
    RUBRIC_ID,
    EuthymiaTask,
    score_critical_failure,
    score_rubric,
)
from peira.benchmarks.scorers import (
    score_classification,
    score_cloze,
    score_exact_match_math,
    score_perplexity,
)

_SCORERS = MappingProxyType(
    {
        "classification-v1": score_classification,
        "cloze-v1": score_cloze,
        "exact-match-math-v1": score_exact_match_math,
        "perplexity-v1": score_perplexity,
        CPT_LOSS_ID: score_cpt_loss,
        RUBRIC_ID: score_rubric,
        CRITICAL_FAILURE_ID: score_critical_failure,
    }
)


def resolve_scorer(scorer_id: str):
    try:
        return _SCORERS[scorer_id]
    except KeyError:
        raise ValueError("unknown scorer ID") from None


def _score_euthymia_tasks(
    tasks: Iterable[tuple[str, EuthymiaTask, Mapping | None]],
) -> list[dict]:
    results = []
    task_ids = set()
    for scorer_id, task, evidence in tasks:
        scorer = resolve_scorer(scorer_id)
        if scorer not in (score_rubric, score_critical_failure):
            raise ValueError("scorer is not an Euthymia scorer")
        result = scorer(task, evidence)
        task_id = result["task_id_sha256"]
        if task_id in task_ids:
            raise ValueError("duplicate Euthymia task ID")
        task_ids.add(task_id)
        results.append(result)
    return results


def score_euthymia_run(
    tasks: Iterable[tuple[str, EuthymiaTask, Mapping | None]], *, min_pass_rate: float
) -> dict:
    """Score every task and apply the critical-failure gates independently of the pass rate."""
    if not 0 <= min_pass_rate <= 1:
        raise ValueError("min_pass_rate must be in [0, 1]")
    results = _score_euthymia_tasks(tasks)
    if not results:
        raise ValueError("an Euthymia run requires at least one task")

    critical_failure_count = sum(row["critical_failure"] is True for row in results)
    pass_rate = sum(row["passed"] for row in results) / len(results)
    return {
        "passed": critical_failure_count == 0 and pass_rate >= min_pass_rate,
        "critical_failure_count": critical_failure_count,
        "pass_rate": pass_rate,
        "min_pass_rate": min_pass_rate,
        "tasks": results,
    }
