"""Frigate integration for the Kinara detector."""

from frigate_detector_kinara.frigate.config import (
    DETECTOR_KEY,
    KinaraDetectorConfig,
)
from frigate_detector_kinara.frigate.detectors.plugins.kinara import (
    KinaraDetector,
)

__all__ = [
    "DETECTOR_KEY",
    "KinaraDetector",
    "KinaraDetectorConfig",
]
