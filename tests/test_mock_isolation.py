from __future__ import annotations


import pytest

from peira.benchmarks.fixture_presets import MOCK_PERFORMANCE_PRESETS, mock_performance
from peira.benchmarks.models import (
    MockModelAdapter,
    ModelSpec,
    QuantizationProfile,
    build_model_adapter,
    default_quantization_registry,
)
from peira.evidence import Capability, ExecutionKind


def test_default_profiles_carry_no_performance_numbers() -> None:
    registry = default_quantization_registry()
    for name in registry.supported_names():
        profile = registry.get(name)
        assert profile.speed_tps is None and profile.vram_gb is None


def test_mock_presets_cover_default_profiles_and_are_mock_only() -> None:
    registry = default_quantization_registry()
    for name in registry.supported_names():
        assert mock_performance(registry.get(name)) == MOCK_PERFORMANCE_PRESETS[name]
        for kind in (ExecutionKind.MEASURED, ExecutionKind.IMPORTED, ExecutionKind.METADATA_ONLY):
            with pytest.raises(ValueError, match="fixture-only"):
                mock_performance(registry.get(name), kind)


def test_unknown_profile_without_override_has_no_preset() -> None:
    profile = QuantizationProfile("x", "fp8", "x", 8, True, "n")
    with pytest.raises(ValueError, match="no mock performance preset"):
        mock_performance(profile)


def test_mock_adapter_declares_capabilities_independent_of_profile() -> None:
    profile = default_quantization_registry().get("fp16")
    adapter = build_model_adapter(ModelSpec("mock", "m"), profile)
    assert isinstance(adapter, MockModelAdapter)
    assert adapter.execution_kind is ExecutionKind.MOCK
    assert adapter.capabilities == {Capability.GENERATION, Capability.LIKELIHOOD}
    assert Capability.TEMPORAL not in adapter.capabilities
    assert Capability.TOOL_EXECUTION not in adapter.capabilities


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_mock_overrides_must_be_positive_and_finite(bad: float) -> None:
    for kwargs in ({"speed_tps": bad, "vram_gb": 1.0}, {"speed_tps": 1.0, "vram_gb": bad}):
        profile = QuantizationProfile("x", "fp8", "x", 8, True, "n", **kwargs)
        with pytest.raises(ValueError, match="finite and > 0"):
            mock_performance(profile)
