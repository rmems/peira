from __future__ import annotations

import math
from dataclasses import dataclass

from peira.benchmarks.datasets import DatasetRecord
from peira.benchmarks.models import Prediction


@dataclass(frozen=True)
class MetricsSummary:
    accuracy: float
    perplexity: float
    throughput: float
    latency_ms: float
    vram_gb: float


class MetricsAccumulator:
    def __init__(self) -> None:
        self._total = 0
        self._scored = 0
        self._correct = 0
        self._logprob_sum = 0.0
        self._token_count = 0
        self._lm_logprob_sum = 0.0
        self._lm_tokens = 0
        self._language_modeling = False

    def add(
        self,
        record: DatasetRecord,
        prediction: Prediction,
        *,
        language_modeling: bool = False,
    ) -> None:
        self._total += 1
        if language_modeling:
            self._language_modeling = True
            self._add_language_model(prediction)
            return
        self._scored += 1
        self._logprob_sum += prediction.logprob
        self._token_count += prediction.tokens

        expected = record.answer_index if record.is_multiple_choice else record.reference
        if prediction.output == expected:
            self._correct += 1

    def _add_language_model(self, prediction: Prediction) -> None:
        values = prediction.token_logprobs or ()
        self._lm_logprob_sum += sum(values)
        self._lm_tokens += len(values)
        self._token_count += len(values)

    def summary(self, total_time_s: float, vram_gb: float) -> MetricsSummary:
        accuracy = self._correct / self._scored if self._scored else 0.0
        if self._lm_tokens:
            perplexity = math.exp(-self._lm_logprob_sum / self._lm_tokens)
        elif self._scored:
            perplexity = math.exp(-self._logprob_sum / self._scored)
        elif self._language_modeling:
            perplexity = math.nan
        else:
            perplexity = 0.0
        throughput = self._token_count / total_time_s if total_time_s else 0.0
        latency_ms = (total_time_s / self._total * 1000.0) if self._total else 0.0

        return MetricsSummary(
            accuracy=accuracy,
            perplexity=perplexity,
            throughput=throughput,
            latency_ms=latency_ms,
            vram_gb=vram_gb,
        )

    @property
    def token_count(self) -> int:
        return self._token_count
