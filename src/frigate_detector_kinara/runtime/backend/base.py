"""Backend interface used by the Kinara runtime."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Tensor = NDArray[np.generic]


@runtime_checkable
class InferenceBackend(Protocol):
    """Interface implemented by Kinara inference backends."""

    @property
    def is_ready(self) -> bool:
        """Return whether the backend is ready to run inference."""
        ...

    def load_model(self, model_path: str) -> None:
        """Load and initialize a compiled inference model."""
        ...

    def infer(self, input_tensor: Tensor) -> list[Tensor]:
        """Run inference and return model output tensors."""
        ...

    def close(self) -> None:
        """Release backend resources."""
        ...
