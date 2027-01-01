from __future__ import annotations

from dataclasses import asdict
from typing import Any

from peira.benchmarks.jsonio import ensure_dir, json_safe, write_json
from peira.benchmarks.metrics import MetricsSummary
from peira.benchmarks.telemetry import SystemSnapshot, TelemetrySnapshot, telemetry_to_dict
from peira.csvio import write_csv


def metrics_to_row(metrics: MetricsSummary) -> dict[str, Any]:
    row = asdict(metrics)
    return row


def telemetry_to_row(telemetry: TelemetrySnapshot | None) -> dict[str, Any]:
    """Flatten telemetry into prefixed CSV/JSON-safe fields."""
    if telemetry is None:
        return _empty_telemetry_row()
    row: dict[str, Any] = {}
    for key, value in telemetry_to_dict(telemetry).items():
        if key == "gpu_metrics":
            continue
        row[f"telemetry_{key}"] = value
    return row


def _empty_telemetry_row() -> dict[str, Any]:
    return {f"telemetry_sys_{key}": None for key in SystemSnapshot.__dataclass_fields__}


__all__ = [
    "ensure_dir",
    "json_safe",
    "write_json",
    "write_csv",
    "metrics_to_row",
    "telemetry_to_row",
]
