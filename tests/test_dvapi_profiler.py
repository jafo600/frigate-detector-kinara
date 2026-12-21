"""DVAPI profiling with a synchronous in-memory SDK."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from frigate_detector_kinara.runtime.backend import dvapi_backend, dvapi_profiler
from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend
from frigate_detector_kinara.runtime.backend.dvapi_profiler import read_stats
from frigate_detector_kinara.runtime.exceptions import (
    KinaraConfigurationError,
    KinaraInferenceError,
)

INPUT = np.zeros((1, 2, 4), dtype=np.int8)[:, :, ::2]


def device(**overrides):
    fields = dict(
        ep_hw_sys_clk=800,
        ep_hw_dram_clk=1600,
        ep_hw_total_inference_cycles=8_000_000,
        ep_hw_fp_cycles=6_000_000,
        input_transfer_time=1.5,
        output_transfer_time=0.25,
    )
    return SimpleNamespace(**(fields | overrides))


@pytest.fixture
def sdk(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("KINARA_DVAPI_PROFILE", raising=False)
    monkeypatch.setenv("KINARA_DVAPI_PROFILE_INTERVAL", "2")
    caplog.set_level(logging.INFO, logger=dvapi_profiler.__name__)
    path = tmp_path / "test.dvm"
    path.touch()
    state = SimpleNamespace(events=[], stats=device(), status=0, size=2)

    class Response:
        @property
        def stats(self):
            state.events.append("stats")
            if isinstance(state.stats, Exception):
                raise state.stats
            return state.stats

        def get_output_tensors(self):
            state.events.append("extract")
            return {0: SimpleNamespace(numpy_data=state.raw)}

        def __del__(self):
            state.events.append("cleanup")
            state.raw.fill(0)

    endpoint = object()

    def infer_sync(inputs, *, timeout, endpoint):
        assert timeout == 123 and endpoint is state.endpoint
        assert inputs[0].flags.c_contiguous
        state.events.append("sync")
        state.raw = np.arange(1, state.size + 1, dtype=np.int8)
        return state.status, None if state.status else Response()

    state.endpoint = endpoint
    state.model = SimpleNamespace(
        input_param=[SimpleNamespace(nch=1, height=2, width=2)],
        output_param=[
            SimpleNamespace(
                nch=1,
                height=2,
                bpp=1,
                postprocess_param=SimpleNamespace(is_signed=True),
            )
        ],
        infer_sync=infer_sync,
        unload=Mock(),
    )
    session = SimpleNamespace(
        get_endpoint_list=lambda: (0, [endpoint]),
        load_model_from_file=lambda *a, **kw: (0, state.model),
        close=Mock(),
    )
    state.path = str(path)

    def load():
        backend = DvapiBackend(timeout_ms=123)
        backend._dvapi = SimpleNamespace(
            dv_status_code=SimpleNamespace(DV_SUCCESS=0),
            DVTensor=lambda array, param: array,
        )
        monkeypatch.setattr(backend, "_create_session", lambda sdk: session)
        backend.load_model(state.path)
        return backend

    state.load = load
    return state


def test_disabled_and_enabled_outputs(sdk, monkeypatch, caplog):
    monkeypatch.setenv("KINARA_PROFILE", "1")
    clock = Mock(side_effect=range(0, 100_000_000, 1_000_000))
    monkeypatch.setattr(dvapi_backend, "perf_counter_ns", clock)
    sdk.model.compiler_stats = [SimpleNamespace(config_name="a", cycles=42)]
    before = sdk.load().infer(INPUT)[0]
    clock.assert_not_called()
    assert not caplog.messages
    assert sdk.events == ["sync", "extract", "cleanup"]
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    monkeypatch.setenv("KINARA_DVAPI_PROFILE_INTERVAL", "1")
    after = sdk.load().infer(INPUT)[0]
    assert sdk.events[3:] == ["sync", "extract", "stats", "cleanup"]
    assert np.array_equal(before, after) and np.array_equal(after, [[1, 2]])
    assert after.dtype == before.dtype == np.int8
    assert not np.shares_memory(after, sdk.raw)
    message = caplog.messages[-1]
    for key in (
        "validation",
        "contiguous",
        "dv_tensor",
        "infer_sync",
        "extraction",
        "conversion_copy",
        "cleanup",
    ):
        assert f"{key}=1.0000" in message
    assert "unaccounted=2.0000 total=9.0000" in message


@pytest.mark.parametrize("interval", ["0", "-1", "abc", "1.5"])
def test_invalid_interval(monkeypatch, interval):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    monkeypatch.setenv("KINARA_DVAPI_PROFILE_INTERVAL", interval)
    with pytest.raises(KinaraConfigurationError, match="INTERVAL"):
        DvapiBackend()


def test_stats_conversion():
    values = read_stats(SimpleNamespace(stats=device()))
    assert values == vars(device()) | {"hw_ms": 10, "fp_ms": 7.5}
    assert read_stats(object()) == {}
    assert read_stats(SimpleNamespace(stats=None)) == {}


@pytest.mark.parametrize("bad", [None, -1, "800", True, float("nan"), float("inf")])
def test_bad_stats(bad):
    stats = device(ep_hw_sys_clk=bad, input_transfer_time=bad, ep_hw_fp_cycles=bad)
    assert read_stats(SimpleNamespace(stats=stats)) == {
        "ep_hw_dram_clk": 1600,
        "ep_hw_total_inference_cycles": 8_000_000,
        "output_transfer_time": 0.25,
    }


def test_partial_windows(sdk, monkeypatch, caplog):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    backend = sdk.load()
    backend.infer(INPUT)
    assert not caplog.messages
    sdk.stats = device(ep_hw_sys_clk=0, input_transfer_time=0.5)
    backend.infer(INPUT)
    assert len(caplog.messages) == 1
    first = caplog.messages[0]
    assert "samples=2" in first and "hw_ms=10(n=1)" in first
    assert "fp_ms=7.5(n=1)" in first and "input_transfer_time=1(n=2)" in first
    sdk.stats = RuntimeError("legacy SDK")
    backend.infer(INPUT)
    sdk.stats = SimpleNamespace(output_transfer_time=0)
    backend.infer(INPUT)
    assert len(caplog.messages) == 2
    assert "hw_ms=NA(n=0)" in caplog.messages[1]
    assert "output_transfer_time=0(n=1)" in caplog.messages[1]


def test_failures_do_not_count(sdk, monkeypatch, caplog):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    backend = sdk.load()
    backend.infer(INPUT)
    sdk.status = 1
    with pytest.raises(KinaraInferenceError, match="status=1"):
        backend.infer(INPUT)
    sdk.status = 0
    sdk.size = 3
    with pytest.raises(KinaraInferenceError, match="expected 2"):
        backend.infer(INPUT)
    assert sdk.events[-3:] == ["sync", "extract", "cleanup"]
    assert not caplog.messages
    sdk.size = 2
    backend.infer(INPUT)
    assert len(caplog.messages) == 1


def test_compiler_and_reload(sdk, monkeypatch, caplog):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    sdk.model.compiler_stats = [
        SimpleNamespace(config_name="a", cycles=42, ips=50, ddr_bandwidth=4.5),
        SimpleNamespace(config_name="b", ips=0),
    ]
    backend = sdk.load()
    backend.infer(INPUT)
    assert len(caplog.messages) == 2
    assert (
        "config_name='a' cycles=42 ips=50 ddr_bandwidth=4.5 estimated_ms=20"
        in caplog.messages[0]
    )
    assert "config_name='b'" in caplog.messages[1]
    assert "estimated_ms" not in caplog.messages[1]
    sdk.model.compiler_stats = []
    backend.load_model(sdk.path)
    backend.infer(INPUT)
    assert len(caplog.messages) == 2
    backend.close()
    assert backend._profiler.samples == 0
    sdk.model.unload.assert_called_with()


def test_invalid_cycles_and_unsupported_property():
    class LegacyStats:
        ep_hw_sys_clk = 800
        ep_hw_total_inference_cycles = 100
        ep_hw_fp_cycles = 101
        output_transfer_time = 0.75

        @property
        def input_transfer_time(self):
            raise NotImplementedError

    assert read_stats(SimpleNamespace(stats=LegacyStats())) == {
        "ep_hw_sys_clk": 800,
        "ep_hw_total_inference_cycles": 100,
        "hw_ms": 0.000125,
        "output_transfer_time": 0.75,
    }
    invalid = device(ep_hw_total_inference_cycles=1.5, ep_hw_fp_cycles=-1)
    assert "hw_ms" not in read_stats(SimpleNamespace(stats=invalid))


def test_logger_failure_does_not_change_results(sdk, monkeypatch):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    monkeypatch.setenv("KINARA_DVAPI_PROFILE_INTERVAL", "1")
    monkeypatch.setattr(dvapi_profiler.logger, "info", Mock(side_effect=OSError))
    sdk.model.compiler_stats = [SimpleNamespace(config_name="a")]
    backend = sdk.load()
    assert np.array_equal(backend.infer(INPUT)[0], [[1, 2]])
    assert sdk.events[-1] == "cleanup"
    assert backend._profiler.samples == 0


def zero_stats():
    return SimpleNamespace(**dict.fromkeys(vars(device()), 0))


def test_all_zero_stats_are_unavailable():
    assert read_stats(SimpleNamespace(stats=zero_stats())) == {}


def test_zero_fp_is_valid():
    values = read_stats(SimpleNamespace(stats=device(ep_hw_fp_cycles=0)))
    assert values["ep_hw_fp_cycles"] == values["fp_ms"] == 0
    assert values["hw_ms"] == 10


def test_zero_transfers_are_valid():
    stats = device(input_transfer_time=0, output_transfer_time=0)
    values = read_stats(SimpleNamespace(stats=stats))
    assert values["input_transfer_time"] == values["output_transfer_time"] == 0


def test_partial_zero_transfer_without_clock():
    stats = SimpleNamespace(input_transfer_time=0)
    assert read_stats(SimpleNamespace(stats=stats)) == {"input_transfer_time": 0}


def test_zero_stats_do_not_dilute_window(sdk, monkeypatch, caplog):
    monkeypatch.setenv("KINARA_DVAPI_PROFILE", "1")
    backend = sdk.load()
    backend.infer(INPUT)
    sdk.stats = zero_stats()
    backend.infer(INPUT)
    assert len(caplog.messages) == 1
    message = caplog.messages[0]
    assert "samples=2" in message
    for key, value in (vars(device()) | {"hw_ms": 10, "fp_ms": 7.5}).items():
        assert f"{key}={value}(n=1)" in message
