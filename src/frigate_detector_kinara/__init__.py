"""Kinara Ara-2 detector integration for Frigate."""

from frigate_detector_kinara.runtime import (
    InferenceBackend,
    KinaraConfigurationError,
    KinaraConnectionError,
    KinaraError,
    KinaraInferenceError,
    KinaraModelError,
    KinaraSdkNotAvailableError,
    Tensor,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "InferenceBackend",
    "KinaraConfigurationError",
    "KinaraConnectionError",
    "KinaraError",
    "KinaraInferenceError",
    "KinaraModelError",
    "KinaraSdkNotAvailableError",
    "Tensor",
    "__version__",
]
