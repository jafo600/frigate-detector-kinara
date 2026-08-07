"""Tests for the reusable inference pipeline."""
from __future__ import annotations

import numpy as np

from frigate_detector_kinara.pipeline import InferencePipeline
from frigate_detector_kinara.postprocessing.base import Detection


class FakeRuntime:
    def __init__(self, outputs: list[np.ndarray]) -> None:
        self.outputs = outputs
        self.received_tensor: np.ndarray | None = None

    def infer(self, tensor: np.ndarray) -> list[np.ndarray]:
        self.received_tensor = tensor
        return self.outputs


class FakePostprocessor:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.received_outputs: list[np.ndarray] | None = None

    def postprocess(self, outputs: list[np.ndarray]) -> list[Detection]:
        self.received_outputs = outputs
        return self.detections


def test_pipeline_passes_data_between_runtime_and_postprocessor() -> None:
    tensor = np.zeros((3, 640, 640), dtype=np.int8)
    outputs = [np.ones((1, 10), dtype=np.int8)]

    expected = [
        Detection(
            class_id=1,
            score=0.9,
            x1=10,
            y1=20,
            x2=30,
            y2=40,
        )
    ]

    runtime = FakeRuntime(outputs)
    postprocessor = FakePostprocessor(expected)
    pipeline = InferencePipeline(runtime, postprocessor)

    result = pipeline.detect(tensor)

    assert runtime.received_tensor is tensor
    assert postprocessor.received_outputs is outputs

    np.testing.assert_allclose(
        result[0],
        np.array(
        [
            1,
            0.9,
            20 / 640,
            10 / 640,
            40 / 640,
            30 / 640,
        ],
        dtype=np.float32,
    ),
    )

    assert result.shape == (20, 6)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous


def test_pipeline_returns_zero_padded_array() -> None:
    pipeline = InferencePipeline(
        FakeRuntime([]),
        FakePostprocessor([]),
    )

    result = pipeline.detect(
        np.zeros((3, 640, 640), dtype=np.int8)
    )

    assert result.shape == (20, 6)
    assert np.count_nonzero(result) == 0
