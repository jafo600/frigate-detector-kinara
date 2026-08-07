"""Bridge exposing the Kinara detector to Frigate's plugin discovery."""

from frigate_detector_kinara.frigate.config import (
    KinaraDetectorConfig,
)
from frigate_detector_kinara.frigate.detectors.plugins.kinara import (
    KinaraDetector,
)

__all__ = [
    "KinaraDetector",
    "KinaraDetectorConfig",
]
