from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

from peira.benchmarks.reporting import telemetry_to_row
from peira.benchmarks.telemetry import (
    GPUMetrics,
    SystemSnapshot,
    TelemetrySnapshot,
    _collect_cuda_version,
    collect_system_snapshot,
    telemetry_to_dict,
    write_telemetry_json,
)


def test_system_snapshot_fields() -> None:
    snap = collect_system_snapshot()
    assert snap.cpu_count_logical is None or isinstance(snap.cpu_count_logical, int)
    assert isinstance(snap.platform, str)
    assert isinstance(snap.python_version, str)


def test_telemetry_to_dict() -> None:
    system = SystemSnapshot(
        cpu_count_logical=8,
        cpu_count_physical=4,
        memory_total_gb=32.0,
        memory_available_gb=16.0,
        gpu_count=1,
        gpu_names=["NVIDIA GeForce RTX 4090"],
        gpu_driver_version="545.23",
        cuda_version="12.4",
        platform="Linux-6.5-x86_64",
        python_version="3.14.0",
    )
    gpu = GPUMetrics(
        index=0,
        name="RTX 4090",
        utilization_percent=85.0,
        memory_used_mb=8000,
        memory_total_mb=24000,
        temperature_c=65,
        power_draw_w=250.0,
        clock_sm_mhz=2000,
        clock_memory_mhz=10500,
    )
    telemetry = TelemetrySnapshot(
        system=system,
        gpu_metrics=[gpu],
    )
    d = telemetry_to_dict(telemetry)
    assert d["sys_cpu_count_logical"] == 8
    assert len(d["gpu_metrics"]) == 1
    assert d["gpu_metrics"][0]["name"] == "RTX 4090"


def test_telemetry_dict_no_gpu() -> None:
    system = SystemSnapshot(
        cpu_count_logical=4,
        cpu_count_physical=2,
        memory_total_gb=None,
        memory_available_gb=None,
        gpu_count=None,
        gpu_names=None,
        gpu_driver_version=None,
        cuda_version=None,
        platform="Linux",
        python_version="3.14.0",
    )
    telemetry = TelemetrySnapshot(system=system)
    d = telemetry_to_dict(telemetry)
    assert d["sys_cpu_count_logical"] == 4
    assert "gpu_metrics" not in d


def test_write_telemetry_json() -> None:
    system = SystemSnapshot(
        cpu_count_logical=4,
        cpu_count_physical=2,
        memory_total_gb=16.0,
        memory_available_gb=8.0,
        gpu_count=None,
        gpu_names=None,
        gpu_driver_version=None,
        cuda_version=None,
        platform="Linux",
        python_version="3.14.0",
    )
    telemetry = TelemetrySnapshot(system=system)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "telemetry.json"
        write_telemetry_json(path, telemetry)
        assert path.exists()
        with path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["sys_cpu_count_logical"] == 4


def test_telemetry_to_row_empty_matches_populated_keys() -> None:
    system = SystemSnapshot(
        cpu_count_logical=4,
        cpu_count_physical=2,
        memory_total_gb=None,
        memory_available_gb=None,
        gpu_count=None,
        gpu_names=None,
        gpu_driver_version=None,
        cuda_version=None,
        platform="Linux",
        python_version="3.14.0",
    )
    empty = telemetry_to_row(None)
    populated = telemetry_to_row(TelemetrySnapshot(system=system))
    assert set(empty) == set(populated)
    assert populated["telemetry_sys_cpu_count_logical"] == 4
    assert empty["telemetry_sys_cpu_count_logical"] is None


def test_cuda_probes_use_static_commands() -> None:
    with mock.patch(
        "peira.benchmarks.telemetry.shutil.which", return_value="/usr/bin/nvidia-smi"
    ), mock.patch(
        "peira.benchmarks.telemetry.subprocess.check_output",
        return_value="NVIDIA-SMI 550.54.14    CUDA Version: 12.4",
    ) as check_output:
        assert _collect_cuda_version() == "12.4"

    check_output.assert_called_once()
    assert check_output.call_args.args[0] == ["nvidia-smi"]


def test_cuda_probe_falls_back_when_tools_are_absent() -> None:
    with mock.patch("peira.benchmarks.telemetry.shutil.which", return_value=None):
        assert _collect_cuda_version() is None
