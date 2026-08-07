"""Kinara detector plugin."""

from __future__ import annotations

from frigate.detectors.detection_api import DetectionApi

from frigate_detector_kinara.engine.kinara_detector_engine import (
    KinaraDetectorEngine,
)


class KinaraDetector(DetectionApi):
    """Native Kinara detector for Frigate."""

    type_key = "kinara"

    def __init__(self, detector_config):
        super().__init__(detector_config)
        self._engine: KinaraDetectorEngine | None = None

    def detect_raw(self, tensor_input):
        if self._engine is None:
            raise RuntimeError("Kinara detector engine has not been initialized.")

        return self._engine.detect(tensor_input)
