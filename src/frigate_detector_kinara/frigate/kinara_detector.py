"""Native Kinara detector plugin for Frigate."""

from __future__ import annotations

from frigate.detectors.detection_api import DetectionApi

from frigate_detector_kinara.frigate.config import KinaraDetectorConfig
from frigate_detector_kinara.pipeline.inference_pipeline import InferencePipeline
from frigate_detector_kinara.postprocessing.yolov8 import YOLOv8Postprocessor
from frigate_detector_kinara.runtime import AraRuntime
from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend


class KinaraDetector(DetectionApi):
    """Native Kinara detector."""

    type_key = "kinara"

    def __init__(self, detector_config: KinaraDetectorConfig):
        super().__init__(detector_config)

        backend = DvapiBackend(
            host=detector_config.host,
            port=detector_config.port,
            model_name=detector_config.model_name,
            sdk_root=detector_config.sdk_root,
            timeout_ms=detector_config.timeout_ms,
        )

        runtime = AraRuntime(backend)
        runtime.load_model(str(detector_config.model.path))

        postprocessor = YOLOv8Postprocessor(
            model_width=detector_config.model.width,
            model_height=detector_config.model.height,
        )

        self._pipeline = InferencePipeline(
            runtime=runtime,
            postprocessor=postprocessor,
        )

    def detect_raw(self, tensor_input):
        return self._pipeline.detect(tensor_input)
