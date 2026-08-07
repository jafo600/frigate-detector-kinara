"""Preprocessing interfaces and result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

Frame = NDArray[np.uint8]
InputTensor = NDArray[np.int8]


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    """Tensor prepared for inference and image scaling metadata."""

    tensor: InputTensor
    original_width: int
    original_height: int
    scale_x: float
    scale_y: float


@runtime_checkable
class Preprocessor(Protocol):
    """Convert an image frame into a tensor accepted by the model."""

    def preprocess(self, frame: Frame) -> PreprocessResult:
        """Prepare a BGR frame for Kinara inference."""
        ...
