"""Inference backend abstractions and implementations."""

from frigate_detector_kinara.runtime.backend.base import InferenceBackend, Tensor
from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend

__all__ = [
    "DvapiBackend",
    "InferenceBackend",
    "Tensor",
]
