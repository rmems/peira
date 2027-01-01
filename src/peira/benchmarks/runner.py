from __future__ import annotations

import json
import os
import platform
import random
import secrets
# Fixed Git queries use argv without a shell.
import subprocess  # nosec B404
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from peira.benchmarks.dataset_cache import provenance_from_metadata
from peira.benchmarks.dataset_support import is_language_modeling as _language_modeling
from peira.benchmarks.datasets import DatasetSpec, LoadedDataset, default_dataset_registry
from peira.benchmarks.fixture_presets import mock_performance
from peira.evidence import ExecutionKind
from peira.benchmarks.metrics import MetricsAccumulator, MetricsSummary
from peira.benchmarks.models import (
    ModelSpec,
    QuantizationProfile,
    build_model_adapter,
    default_quantization_registry,
    scoped_seed,
)
from peira.benchmarks.wikitext.scoring import language_model_corpus_prediction
from peira.benchmarks.reporting import metrics_to_row, telemetry_to_row, write_csv, write_json
from peira.benchmarks.telemetry import (
    TelemetrySnapshot,
    collect_telemetry_snapshot,
    telemetry_to_dict,
    write_telemetry_json,
)


@dataclass(frozen=True)
class RunMetadata:
    run_id: str
    run_name: str
    seed: int
    git_commit: str
    git_branch: str
    host: str
    os: str
    cpu: str
    cpu_count: int | None
    timestamp: str
    telemetry: TelemetrySnapshot


@dataclass(frozen=True)
class DatasetResult:
    dataset: str
    split: str
    sample_count: int
    quantization: QuantizationProfile
    metrics: MetricsSummary
    telemetry: TelemetrySnapshot | None = None
    dataset_upstream_license: str | None = None
    dataset_license_scope: str | None = None
    dataset_source_uri: str | None = None
    dataset_resolved_revision: str | None = None
    dataset_cache_key: str | None = None
    dataset_load_source: str | None = None
    dataset_fallback: bool = False
    dataset_hf_error: str | None = None


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


#: Recorded for commit and branch when the git provenance cannot be read.
UNKNOWN_GIT_INFO = "unknown"

_GIT_TIMEOUT_SECONDS = 5
_PEIRA_PROJECT_MARKERS = ('name = "peira"', "name = 'peira'")
_GIT_REPO_ENV_OVERRIDES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_PREFIX",
)


def _peira_checkout_root() -> Path | None:
    """Return the Peira source checkout that owns this running package.

    Wheel installs live under site-packages, so they have no verified checkout
    and must not inherit Git metadata from the caller's working directory.
    """
    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        pyproject = parent / "pyproject.toml"
        src_dir = parent / "src"
        if not pyproject.is_file() or not src_dir.is_dir():
            continue
        try:
            project_text = pyproject.read_text(encoding="utf-8")
        except OSError:
            continue
        if not any(marker in project_text for marker in _PEIRA_PROJECT_MARKERS):
            continue
        expected = (src_dir / "peira" / "benchmarks" / "runner.py").resolve()
        if module_path != expected:
            return None
        return parent
    return None


def _git_env() -> dict[str, str]:
    """Drop Git repository-selection overrides inherited from the caller."""
    env = os.environ.copy()
    for key in _GIT_REPO_ENV_OVERRIDES:
        env.pop(key, None)
    return env


def _checkout_git_matches(checkout: Path) -> bool:
    """True only when Git reports this checkout as its own top-level tree."""
    if not (checkout / ".git").exists():
        return False
    try:
        completed = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--show-toplevel"],
            cwd=checkout,
            env=_git_env(),
            timeout=_GIT_TIMEOUT_SECONDS,
            capture_output=True,
            text=True,
            check=True,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return False
    reported = completed.stdout.strip()
    if not reported:
        return False
    return Path(reported).resolve() == checkout.resolve()


def _git_commit(checkout: Path) -> str:
    """Return HEAD of the verified Peira checkout, or UNKNOWN_GIT_INFO."""
    try:
        completed = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"],
            cwd=checkout,
            env=_git_env(),
            timeout=_GIT_TIMEOUT_SECONDS,
            capture_output=True,
            text=True,
            check=True,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return UNKNOWN_GIT_INFO
    return completed.stdout.strip() or UNKNOWN_GIT_INFO


def _git_branch(checkout: Path) -> str:
    """Return the verified checkout branch, or UNKNOWN_GIT_INFO."""
    try:
        completed = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=checkout,
            env=_git_env(),
            timeout=_GIT_TIMEOUT_SECONDS,
            capture_output=True,
            text=True,
            check=True,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ):
        return UNKNOWN_GIT_INFO
    return completed.stdout.strip() or UNKNOWN_GIT_INFO


def get_git_info() -> tuple[str, str]:
    """Return Peira checkout provenance, or ("unknown", "unknown")."""
    checkout = _peira_checkout_root()
    if checkout is None or not _checkout_git_matches(checkout):
        return UNKNOWN_GIT_INFO, UNKNOWN_GIT_INFO
    return _git_commit(checkout), _git_branch(checkout)


def _build_run_id(commit: str) -> str:
    """Build a run id unique across concurrent runs of the same commit.

    The commit prefix alone does not separate two runs, and the timestamp
    repeats when parallel jobs start in the same millisecond. Colliding ids
    resolve to the same JSON, CSV and telemetry paths, so the later run would
    silently overwrite the earlier one's reports. Both halves of the timestamp
    come from a single clock reading so they cannot straddle a second.
    """
    now = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    millis = int(now % 1 * 1000)
    return f"{stamp}.{millis:03d}Z-{commit[:7]}-{secrets.token_hex(4)}"


def build_metadata(run_name: str, seed: int) -> RunMetadata:
    commit, branch = get_git_info()
    telemetry = collect_telemetry_snapshot()
    return RunMetadata(
        run_id=_build_run_id(commit),
        run_name=run_name,
        seed=seed,
        git_commit=commit,
        git_branch=branch,
        host=platform.node(),
        os=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count(),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        telemetry=telemetry,
    )


def load_datasets(config: dict[str, Any], base_path: Path) -> list[LoadedDataset]:
    registry = default_dataset_registry()
    cache_cfg = config.get("dataset_cache") or {}
    datasets = []
    for raw in config["datasets"]:
        spec = DatasetSpec.from_dict(raw)
        spec = _apply_dataset_cache_defaults(spec, cache_cfg, base_path)
        if spec.path:
            path = Path(spec.path)
            if not path.is_absolute():
                spec = replace(spec, path=str((base_path / path).resolve()))
        loader = registry.loader_for(spec.source)
        datasets.append(loader.load(spec))
    return datasets


def _resolve_cache_root(raw: str, base_path: Path) -> str:
    root = Path(raw).expanduser()
    if not root.is_absolute():
        root = (base_path / root).resolve()
    return str(root)


def _apply_dataset_cache_defaults(
    spec: DatasetSpec,
    cache_cfg: dict[str, Any],
    base_path: Path,
) -> DatasetSpec:
    updates: dict[str, Any] = {}
    if spec.cache_mode is None and cache_cfg.get("mode"):
        updates["cache_mode"] = cache_cfg["mode"]
    if spec.cache_root:
        updates["cache_root"] = _resolve_cache_root(spec.cache_root, base_path)
    elif cache_cfg.get("root"):
        updates["cache_root"] = _resolve_cache_root(str(cache_cfg["root"]), base_path)
    if spec.cache_dir:
        updates["cache_dir"] = _resolve_cache_root(spec.cache_dir, base_path)
    if updates:
        return replace(spec, **updates)
    return spec


def run_benchmarks(
    config_path: Path,
    output_dir: Path,
    formats: list[str],
    seed_override: int | None = None,
) -> RunMetadata:
    config = load_config(config_path)
    metadata, _results = run_benchmarks_from_config(
        config,
        output_dir,
        formats,
        seed_override,
        config_base_path=config_path.parent,
    )
    return metadata


def run_benchmarks_from_config(
    config: dict[str, Any],
    output_dir: Path,
    formats: list[str],
    seed_override: int | None = None,
    *,
    config_base_path: Path,
) -> tuple[RunMetadata, list[DatasetResult]]:
    """Run a benchmark from an in-memory config."""
    run_name = config.get("run_name", "benchmark-run")
    seed = seed_override if seed_override is not None else config.get("seed", 0)
    metadata = build_metadata(run_name, seed)
    model_spec = ModelSpec.from_dict(config["model"])
    results = _evaluate_datasets(
        model_spec,
        load_datasets(config, config_base_path),
        config.get("quantization") or ["fp16"],
        _EvalContext(seed=seed, telemetry=metadata.telemetry),
    )
    write_reports(output_dir, formats, metadata, model_spec, results)
    return metadata, results


@dataclass(frozen=True)
class _EvalContext:
    seed: int
    telemetry: TelemetrySnapshot


def _evaluate_datasets(
    model_spec: ModelSpec,
    datasets: list[LoadedDataset],
    quantization_names: list[str],
    ctx: _EvalContext,
) -> list[DatasetResult]:
    registry = default_quantization_registry()
    results: list[DatasetResult] = []
    for quant_name in quantization_names:
        profile = registry.get(quant_name)
        adapter = build_model_adapter(model_spec, profile)
        for dataset in datasets:
            results.append(_evaluate_dataset(adapter, profile, dataset, ctx))
    return results


def _evaluate_dataset(
    adapter: Any,
    profile: QuantizationProfile,
    dataset: LoadedDataset,
    ctx: _EvalContext,
) -> DatasetResult:
    scoped = scoped_seed(ctx.seed, adapter.spec.name, dataset.spec.name)
    accumulator = MetricsAccumulator()
    language_modeling = _language_modeling(dataset)
    if language_modeling and dataset.records:
        prediction = language_model_corpus_prediction(adapter, dataset.records)
        accumulator.add(dataset.records[0], prediction, language_modeling=True)
    for index, record in enumerate(dataset.records):
        if language_modeling:
            continue
        # Deterministic benchmark RNG — not crypto (Bandit B311).
        record_rng = random.Random(  # nosec B311
            scoped_seed(scoped, str(index), profile.name)
        )
        prediction = adapter.predict(record, record_rng)
        accumulator.add(record, prediction)
    # Fixture-only: speed/VRAM are mock presets and are refused for other kinds.
    kind = ExecutionKind.MOCK if adapter.spec.backend == "mock" else ExecutionKind.MEASURED
    preset = mock_performance(profile, kind)
    total_time = (
        accumulator.token_count / preset.speed_tps if preset.speed_tps else 0.0
    )
    provenance = provenance_from_metadata(dataset.metadata)
    return DatasetResult(
        dataset=dataset.spec.name,
        split=dataset.spec.split,
        sample_count=len(dataset.records),
        quantization=profile,
        metrics=accumulator.summary(total_time, preset.vram_gb),
        telemetry=ctx.telemetry,
        dataset_upstream_license=provenance["dataset_upstream_license"],
        dataset_license_scope=provenance["dataset_license_scope"],
        dataset_source_uri=provenance["dataset_source_uri"],
        dataset_resolved_revision=provenance["dataset_resolved_revision"],
        dataset_cache_key=provenance["dataset_cache_key"],
        dataset_load_source=provenance["dataset_load_source"],
        dataset_fallback=provenance["dataset_fallback"],
        dataset_hf_error=provenance["dataset_hf_error"],
    )


def write_reports(
    output_dir: Path,
    formats: list[str],
    metadata: RunMetadata,
    model_spec: ModelSpec,
    results: list[DatasetResult],
) -> None:
    rows = []
    for result in results:
        row = {
            "run_id": metadata.run_id,
            "run_name": metadata.run_name,
            "seed": metadata.seed,
            "git_commit": metadata.git_commit,
            "git_branch": metadata.git_branch,
            "host": metadata.host,
            "os": metadata.os,
            "cpu": metadata.cpu,
            "cpu_count": metadata.cpu_count,
            "timestamp": metadata.timestamp,
            "model_name": model_spec.name,
            "model_backend": model_spec.backend,
            "model_revision": model_spec.revision,
            "dataset": result.dataset,
            "split": result.split,
            "sample_count": result.sample_count,
            "dataset_upstream_license": result.dataset_upstream_license,
            "dataset_license_scope": result.dataset_license_scope,
            "dataset_source_uri": result.dataset_source_uri,
            "dataset_resolved_revision": result.dataset_resolved_revision,
            "dataset_cache_key": result.dataset_cache_key,
            "dataset_load_source": result.dataset_load_source,
            "dataset_fallback": result.dataset_fallback,
            "dataset_hf_error": result.dataset_hf_error,
            "quantization": result.quantization.name,
            "precision": result.quantization.precision,
            "quantization_format": result.quantization.format,
            "quantization_bits": result.quantization.bits,
            **metrics_to_row(result.metrics),
            **telemetry_to_row(result.telemetry),
        }
        rows.append(row)

    payload = {
        "run": {
            "run_id": metadata.run_id,
            "run_name": metadata.run_name,
            "seed": metadata.seed,
            "git_commit": metadata.git_commit,
            "git_branch": metadata.git_branch,
            "host": metadata.host,
            "os": metadata.os,
            "cpu": metadata.cpu,
            "cpu_count": metadata.cpu_count,
            "timestamp": metadata.timestamp,
            "model": {
                "name": model_spec.name,
                "backend": model_spec.backend,
                "revision": model_spec.revision,
            },
            "telemetry": telemetry_to_dict(metadata.telemetry),
        },
        "results": rows,
    }

    run_id = metadata.run_id
    if "json" in formats:
        write_json(output_dir / "json" / f"{run_id}.json", payload)
    if "csv" in formats:
        write_csv(output_dir / "csv" / f"{run_id}.csv", rows)
    write_telemetry_json(
        output_dir / "telemetry" / f"{run_id}.telemetry.json",
        metadata.telemetry,
    )
