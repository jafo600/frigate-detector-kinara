"""High-level runtime API for Kinara inference."""

from __future__ import annotations

from frigate_detector_kinara.runtime.backend import InferenceBackend, Tensor


class AraRuntime:
    """High-level wrapper around a Kinara inference backend."""

    def __init__(self, backend: InferenceBackend) -> None:
        """Create a runtime using the provided backend."""
        self._backend = backend

    @property
    def is_ready(self) -> bool:
        """Return whether the runtime is ready for inference."""
        return self._backend.is_ready

    def load_model(self, model_path: str) -> None:
        """Load a compiled Kinara model."""
        self._backend.load_model(model_path)

    def infer(self, tensor: Tensor) -> list[Tensor]:
        """Run inference."""
        return self._backend.infer(tensor)

    def close(self) -> None:
        """Release backend resources."""
        self._backend.close()

    def __enter__(self) -> AraRuntime:
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Leave context manager."""
        self.close()
