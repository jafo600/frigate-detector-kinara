"""Integration test for the real Kinara Ara-2 pipeline."""

from __future__ import annotations

import os

import numpy as np
import pytest

from frigate_detector_kinara.pipeline.inference_pipeline import InferencePipeline
from frigate_detector_kinara.postprocessing.yolov8 import YOLOv8Postprocessor
from frigate_detector_kinara.runtime import AraRuntime
from frigate_detector_kinara.runtime.backend.dvapi_backend import DvapiBackend


MODEL_PATH = "/opt/kinara/models/model.dvm"
SDK_ROOT = "/opt/kinara"
KINARA_HOST = "192.168.1.10"
KINARA_PORT = 5000


@pytest.mark.integration
def test_pipeline_real_ara2() -> None:
    """Run the full pipeline against a real Kinara Ara-2 device."""
    if not os.path.isfile(MODEL_PATH):
        pytest.skip("Kinara model is not available in this environment.")

    backend = DvapiBackend(
        host=KINARA_HOST,
        port=KINARA_PORT,
        sdk_root=SDK_ROOT,
        model_name="pytest-yolov8",
        timeout_ms=60_000,
    )

    runtime = AraRuntime(backend)

    try:
        runtime.load_model(MODEL_PATH)

        pipeline = InferencePipeline(
            runtime=runtime,
            postprocessor=YOLOv8Postprocessor(
                model_width=640,
                model_height=640,
            ),
        )

        tensor = np.zeros((3, 640, 640), dtype=np.int8)
        detections = pipeline.detect(tensor)

        assert detections.shape == (20, 6)
        assert detections.dtype == np.float32
        assert detections.flags.c_contiguous
        assert np.isfinite(detections).all()

    finally:
        runtime.close()
