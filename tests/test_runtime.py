"""Tests for the high-level Kinara runtime API."""

from __future__ import annotations

import numpy as np

from frigate_detector_kinara.runtime import AraRuntime, Tensor


class FakeBackend:
    """In-memory backend used for runtime tests."""

    def __init__(self) -> None:
        """Initialize the fake backend."""
        self.loaded_model: str | None = None
        self.closed = False
        self.inference_calls = 0

    @property
    def is_ready(self) -> bool:
        """Return whether a model has been loaded and the backend is open."""
        return self.loaded_model is not None and not self.closed

    def load_model(self, model_path: str) -> None:
        """Record the loaded model path."""
        self.loaded_model = model_path

    def infer(self, input_tensor: Tensor) -> list[Tensor]:
        """Return a copy of the supplied tensor."""
        self.inference_calls += 1
        return [input_tensor.copy()]

    def close(self) -> None:
        """Mark the backend as closed."""
        self.closed = True


def test_runtime_loads_model() -> None:
    """Runtime should delegate model loading to the backend."""
    backend = FakeBackend()
    runtime = AraRuntime(backend)

    runtime.load_model("/models/model.dvm")

    assert backend.loaded_model == "/models/model.dvm"
    assert runtime.is_ready is True


def test_runtime_runs_inference() -> None:
    """Runtime should delegate inference and return backend outputs."""
    backend = FakeBackend()
    runtime = AraRuntime(backend)
    runtime.load_model("/models/model.dvm")

    input_tensor = np.zeros((1, 3, 640, 640), dtype=np.int8)
    outputs = runtime.infer(input_tensor)

    assert backend.inference_calls == 1
    assert len(outputs) == 1
    np.testing.assert_array_equal(outputs[0], input_tensor)


def test_runtime_closes_backend() -> None:
    """Runtime should release backend resources."""
    backend = FakeBackend()
    runtime = AraRuntime(backend)

    runtime.close()

    assert backend.closed is True


def test_runtime_context_manager_closes_backend() -> None:
    """Leaving the context manager should close the backend."""
    backend = FakeBackend()

    with AraRuntime(backend) as runtime:
        runtime.load_model("/models/model.dvm")
        assert runtime.is_ready is True

    assert backend.closed is True
