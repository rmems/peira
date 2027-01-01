from __future__ import annotations

import logging
import os
import platform
import shutil
# Fixed CUDA probes use argv without a shell.
import subprocess  # nosec B404
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from peira.benchmarks.jsonio import write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SystemSnapshot:
    """Cross-platform hardware snapshot collected at benchmark start."""

    cpu_count_logical: int | None
    cpu_count_physical: int | None
    memory_total_gb: float | None
    memory_available_gb: float | None
    gpu_count: int | None
    gpu_names: list[str] | None
    gpu_driver_version: str | None
    cuda_version: str | None
    platform: str
    python_version: str


@dataclass(frozen=True)
class GPUMetrics:
    """GPU telemetry when pynvml / nvidia-ml-py is available."""

    index: int
    name: str
    utilization_percent: float | None
    memory_used_mb: int | None
    memory_total_mb: int | None
    temperature_c: int | None
    power_draw_w: float | None
    clock_sm_mhz: int | None
    clock_memory_mhz: int | None


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Complete telemetry collected for a benchmark run or dataset."""

    system: SystemSnapshot
    gpu_metrics: list[GPUMetrics] | None = None


# ---------------------------------------------------------------------------
# System collectors (no CUDA kernels)
# ---------------------------------------------------------------------------

def collect_system_snapshot() -> SystemSnapshot:
    cpu_count_logical = os.cpu_count()
    cpu_count_physical = None
    memory_total_gb = None
    memory_available_gb = None

    try:
        import psutil

        cpu_count_physical = psutil.cpu_count(logical=False)
        mem = psutil.virtual_memory()
        memory_total_gb = mem.total / (1024**3)
        memory_available_gb = mem.available / (1024**3)
    except ImportError:
        pass

    gpu_count, gpu_names, gpu_driver = _collect_gpu_info_nvidia()
    cuda_version = _collect_cuda_version()

    return SystemSnapshot(
        cpu_count_logical=cpu_count_logical,
        cpu_count_physical=cpu_count_physical,
        memory_total_gb=memory_total_gb,
        memory_available_gb=memory_available_gb,
        gpu_count=gpu_count,
        gpu_names=gpu_names,
        gpu_driver_version=gpu_driver,
        cuda_version=cuda_version,
        platform=platform.platform(),
        python_version=platform.python_version(),
    )


def _nvidia_smi_output() -> str:
    if shutil.which("nvidia-smi") is None:
        return ""
    try:
        return subprocess.check_output(  # nosec B603
            ["nvidia-smi"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        logger.debug("Could not query CUDA with nvidia-smi", exc_info=True)
        return ""


def _nvcc_version_output() -> str:
    if shutil.which("nvcc") is None:
        return ""
    try:
        return subprocess.check_output(  # nosec B603
            ["nvcc", "--version"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        logger.debug("Could not query CUDA with nvcc", exc_info=True)
        return ""


def _collect_cuda_version() -> str | None:
    output = _nvidia_smi_output()
    _, marker, version = output.partition("CUDA Version:")
    if marker and (parts := version.split()):
        return parts[0]

    output = _nvcc_version_output()
    _, marker, version = output.partition("release ")
    if marker:
        return version.partition(",")[0].strip()

    return None


def _collect_gpu_info_nvidia() -> tuple[int | None, list[str] | None, str | None]:
    """Use pynvml if available; otherwise return None. No CUDA kernels."""
    try:
        from pynvml import (
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetName,
            nvmlInit,
            nvmlShutdown,
            nvmlSystemGetDriverVersion,
        )

        nvmlInit()
        try:
            count = nvmlDeviceGetCount()
            names = []
            for i in range(count):
                handle = nvmlDeviceGetHandleByIndex(i)
                name_bytes = nvmlDeviceGetName(handle)
                names.append(name_bytes.decode("utf-8") if isinstance(name_bytes, bytes) else str(name_bytes))
            driver = nvmlSystemGetDriverVersion()
            driver_str = driver.decode("utf-8") if isinstance(driver, bytes) else str(driver)
            return count, names, driver_str
        finally:
            nvmlShutdown()
    except Exception:
        return None, None, None


def collect_gpu_metrics() -> list[GPUMetrics] | None:
    """Per-GPU telemetry when pynvml is available."""
    try:
        from pynvml import (
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetClockInfo,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetName,
            nvmlDeviceGetPowerUsage,
            nvmlDeviceGetTemperature,
            nvmlDeviceGetUtilizationRates,
            nvmlInit,
            nvmlShutdown,
            NVML_CLOCK_SM,
            NVML_CLOCK_MEM,
            NVML_TEMPERATURE_GPU,
        )

        nvmlInit()
        try:
            metrics: list[GPUMetrics] = []
            count = nvmlDeviceGetCount()
            for i in range(count):
                handle = nvmlDeviceGetHandleByIndex(i)
                name_bytes = nvmlDeviceGetName(handle)
                name = name_bytes.decode("utf-8") if isinstance(name_bytes, bytes) else str(name_bytes)

                util = None
                try:
                    util = nvmlDeviceGetUtilizationRates(handle).gpu
                except Exception:
                    logger.debug("GPU %s utilization unavailable", i, exc_info=True)

                mem_used = None
                mem_total = None
                try:
                    mem = nvmlDeviceGetMemoryInfo(handle)
                    mem_used = mem.used // (1024 * 1024)
                    mem_total = mem.total // (1024 * 1024)
                except Exception:
                    logger.debug("GPU %s memory unavailable", i, exc_info=True)

                temp = None
                try:
                    temp = nvmlDeviceGetTemperature(handle, NVML_TEMPERATURE_GPU)
                except Exception:
                    logger.debug("GPU %s temperature unavailable", i, exc_info=True)

                power = None
                try:
                    power = nvmlDeviceGetPowerUsage(handle) / 1000.0
                except Exception:
                    logger.debug("GPU %s power unavailable", i, exc_info=True)

                clock_sm = None
                try:
                    clock_sm = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_SM)
                except Exception:
                    logger.debug("GPU %s SM clock unavailable", i, exc_info=True)

                clock_mem = None
                try:
                    clock_mem = nvmlDeviceGetClockInfo(handle, NVML_CLOCK_MEM)
                except Exception:
                    logger.debug("GPU %s memory clock unavailable", i, exc_info=True)

                metrics.append(
                    GPUMetrics(
                        index=i,
                        name=name,
                        utilization_percent=util,
                        memory_used_mb=mem_used,
                        memory_total_mb=mem_total,
                        temperature_c=temp,
                        power_draw_w=power,
                        clock_sm_mhz=clock_sm,
                        clock_memory_mhz=clock_mem,
                    )
                )
            return metrics
        finally:
            nvmlShutdown()
    except Exception:
        return None


def collect_telemetry_snapshot() -> TelemetrySnapshot:
    system = collect_system_snapshot()
    gpu_metrics = collect_gpu_metrics()
    return TelemetrySnapshot(system=system, gpu_metrics=gpu_metrics)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def telemetry_to_dict(telemetry: TelemetrySnapshot) -> dict[str, Any]:
    """Convert a TelemetrySnapshot to a plain dict for JSON/CSV embedding."""
    d: dict[str, Any] = {}
    sys_dict = asdict(telemetry.system)
    for k, v in sys_dict.items():
        d[f"sys_{k}"] = v
    if telemetry.gpu_metrics:
        d["gpu_metrics"] = [asdict(g) for g in telemetry.gpu_metrics]
    return d


def write_telemetry_json(path: Path, telemetry: TelemetrySnapshot) -> None:
    """Write the standalone telemetry artifact as standard JSON.

    A benchmark run writes this alongside its main report, and hardware probes
    can legitimately yield a non-finite reading, so it goes through the same
    guard as every other report rather than calling json.dump directly.
    """
    write_json(path, telemetry_to_dict(telemetry))
