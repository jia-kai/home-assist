"""Focused model-free checks for TTS OpenVINO cache compilation policy."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hoast import runtime
from hoast.tts2.engine import TTS, Stage, TTSConfig


def test_tts_default_cpu_cache_capacity_matches_qualified_bound() -> None:
    """Keep the selected finite CPU cache default without loading model assets."""
    assert TTSConfig().cpu_runtime_cache_capacity == 32


@pytest.mark.parametrize("playback_only", [False, True])
def test_tts_configures_budget_before_creating_core(
    monkeypatch: pytest.MonkeyPatch, playback_only: bool
) -> None:
    """Apply direct-engine CPU policy before native core creation unless playback-only.

    Args:
        monkeypatch:
            Replaces CPU policy and native core creation with ordered mocks.

        playback_only:
            Whether construction must avoid both policy and inference ownership.

    """
    events: list[str] = []
    budget = Mock(side_effect=lambda _threads: events.append("budget"))
    native_core = Mock()
    factory = Mock(side_effect=lambda: events.append("core") or native_core)
    monkeypatch.setattr("hoast.tts2.engine.configure_cpu_budget", budget)
    monkeypatch.setattr("hoast.tts2.engine.ov.Core", factory)

    engine = TTS(playback_only=playback_only)

    assert events == ([] if playback_only else ["budget", "core"])
    if not playback_only:
        budget.assert_called_once_with(2)
        factory.assert_called_once_with()
    engine.close()


@pytest.mark.parametrize("capacity", [0, 1, 32, 128])
def test_stage_cpu_compile_requests_configured_runtime_cache_capacity(
    capacity: int,
) -> None:
    """Pass the configured CPU cache capacity and other CPU properties.

    Args:
        capacity:
            Nonnegative native entry limit supplied explicitly to the CPU stage.

    """
    core = Mock()
    compiled = Mock(inputs=[])
    core.compile_model.return_value = compiled
    config = TTSConfig(threads=2, cpu_runtime_cache_capacity=capacity)

    Stage(core, Path("minimal.xml"), config, "CPU")

    properties = core.compile_model.call_args.args[2]
    assert properties["CPU_RUNTIME_CACHE_CAPACITY"] == capacity
    assert properties["INFERENCE_NUM_THREADS"] == 2
    assert properties["ENABLE_CPU_PINNING"] is False
    assert properties["PERFORMANCE_HINT"] == "LATENCY"
    assert properties["NUM_STREAMS"] == "1"
    assert properties["INFERENCE_PRECISION_HINT"] == "f32"
    assert properties["PERF_COUNT"] is False


@pytest.mark.parametrize("capacity", [-1, -32, 2**31, 2**63])
def test_tts_config_rejects_out_of_range_cpu_runtime_cache_capacity(
    capacity: int,
) -> None:
    """Reject native integer overflows and negative limits before loading models.

    Args:
        capacity:
            Entry limit outside the native nonnegative signed 32-bit range.

    """
    with pytest.raises(ValueError, match="must be between 0 and 2147483647"):
        TTSConfig(cpu_runtime_cache_capacity=capacity)


def test_tts_config_accepts_maximum_native_cpu_cache_capacity() -> None:
    """Accept the scalar native upper bound without graph or cache allocation."""
    config = TTSConfig(cpu_runtime_cache_capacity=2**31 - 1)
    assert config.cpu_runtime_cache_capacity == 2**31 - 1


@pytest.mark.parametrize("capacity", [True, False, 1.0, "1"])
def test_tts_config_rejects_non_integer_cpu_runtime_cache_capacity(
    capacity: object,
) -> None:
    """Require an exact integer cache limit, excluding bool and coercion.

    Args:
        capacity:
            Invalid scalar deliberately supplied across the typed boundary.

    """
    with pytest.raises(TypeError, match="must be an integer"):
        TTSConfig(cpu_runtime_cache_capacity=capacity)  # type: ignore[arg-type]


def test_stage_gpu_compile_omits_cpu_only_properties() -> None:
    """Keep CPU runtime-cache, thread and pinning settings off GPU compilation."""
    core = Mock()
    core.compile_model.return_value = Mock(inputs=[])
    config = TTSConfig(
        threads=1,
        backend="GPU",
        gpu_precision="f16",
        cpu_runtime_cache_capacity=128,
    )

    Stage(core, Path("minimal.xml"), config, "GPU")

    properties = core.compile_model.call_args.args[2]
    assert "CPU_RUNTIME_CACHE_CAPACITY" not in properties
    assert "INFERENCE_NUM_THREADS" not in properties
    assert "ENABLE_CPU_PINNING" not in properties
    assert properties["INFERENCE_PRECISION_HINT"] == "f16"


def test_stage_does_not_retry_unsupported_cpu_cache_property() -> None:
    """Propagate runtime property errors without retrying with weaker controls."""
    core = Mock()
    failure = RuntimeError("unsupported CPU_RUNTIME_CACHE_CAPACITY")
    core.compile_model.side_effect = failure

    with pytest.raises(RuntimeError, match="unsupported CPU_RUNTIME_CACHE_CAPACITY"):
        Stage(core, Path("minimal.xml"), TTSConfig(cpu_runtime_cache_capacity=0), "CPU")

    core.compile_model.assert_called_once()


def test_cpu_budget_configures_cache_before_native_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configure primitive retention before creating or limiting native pools.

    Args:
        monkeypatch:
            Replaces native pool, thread and affinity operations with safe mocks.

    """
    events: list[str] = []
    monkeypatch.setattr(runtime, "_initial_affinity", None)
    monkeypatch.setattr(runtime, "_limits", [])
    monkeypatch.setattr(runtime.os, "environ", dict(os.environ))
    controller = Mock()
    controller.select.return_value.limit.side_effect = lambda **kwargs: events.append(
        "pool-limit"
    )
    monkeypatch.setattr(
        runtime, "configure_cpu_primitive_cache", lambda: events.append("cache")
    )
    monkeypatch.setattr(
        runtime, "ThreadpoolController", lambda: events.append("pool") or controller
    )
    monkeypatch.setattr(
        runtime, "threadpool_limits", lambda **kwargs: events.append("pool-limit")
    )
    monkeypatch.setattr(runtime.os, "sched_getaffinity", lambda _pid: {0, 1})
    monkeypatch.setattr(runtime.os, "sched_setaffinity", lambda *_args: None)
    monkeypatch.setattr(
        runtime.psutil, "Process", lambda: SimpleNamespace(threads=list)
    )

    runtime.configure_cpu_budget(1)

    assert events[0] == "cache"
    assert events.index("cache") < events.index("pool")
    assert events.index("cache") < events.index("pool-limit")


def test_installed_openvino_cpu_runtime_accepts_cache_property(tmp_path: Path) -> None:
    """Compile a tiny CPU graph in isolation with the explicit cache property.

    Args:
        tmp_path:
            Provides disposable XML/BIN graph files; no model assets are used.

    """
    script = """
from pathlib import Path
import sys
import numpy as np
import openvino as ov
from hoast.tts2.engine import Stage, TTSConfig
root = Path(sys.argv[1])
parameter = ov.opset13.parameter([1, 2], np.float32, name="input")
model = ov.Model([ov.opset13.relu(parameter)], [parameter], "cache-policy-smoke")
xml = root / "minimal.xml"
ov.save_model(model, xml)
stage = Stage(
    ov.Core(), xml, TTSConfig(threads=1, cpu_runtime_cache_capacity=32), "CPU"
)
assert stage.device == "CPU"
assert stage.compiled is not None
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
