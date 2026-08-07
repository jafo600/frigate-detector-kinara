"""Frigate plugin integration for the Kinara detector."""

from .config import DETECTOR_KEY, KinaraDetectorConfig
from .kinara_detector import KinaraDetector

__all__ = [
    "DETECTOR_KEY",
    "KinaraDetector",
    "KinaraDetectorConfig",
]
