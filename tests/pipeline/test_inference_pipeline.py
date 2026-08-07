"""Tests for the reusable inference pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from frigate_detector_kinara.pipeline import InferencePipeline


class FakeRuntime:
    def __init__(self, outputs: list[np.ndarray]) -> None:
        self.outputs = outputs
        self.received_tensor: np.ndarray | None = None

    def infer(self, tensor: np.ndarray) -> list[np.ndarray]:
        self.received_tensor = tensor
        return self.outputs


class FakePostprocessor:
    def __init__(self, detections: np.ndarray) -> None:
        self.detections = detections
        self.received_outputs: list[np.ndarray] | None = None

    def process(self, outputs: list[np.ndarray]) -> np.ndarray:
        self.received_outputs = outputs
        return self.detections


def test_pipeline_passes_data_between_runtime_and_postprocessor() -> None:
    tensor = np.zeros((3, 640, 640), dtype=np.int8)
    outputs = [np.ones((1, 10), dtype=np.int8)]
    expected = np.zeros((20, 6), dtype=np.float64)

    runtime = FakeRuntime(outputs)
    postprocessor = FakePostprocessor(expected)
    pipeline = InferencePipeline(runtime, postprocessor)

    result = pipeline.detect(tensor)

    assert runtime.received_tensor is tensor
    assert postprocessor.received_outputs is outputs
    assert result.shape == (20, 6)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous


def test_pipeline_rejects_invalid_detection_shape() -> None:
    runtime = FakeRuntime([])
    postprocessor = FakePostprocessor(np.zeros((10, 6), dtype=np.float32))
    pipeline = InferencePipeline(runtime, postprocessor)

    with pytest.raises(ValueError, match=r"shape \(20, 6\)"):
        pipeline.detect(np.zeros((3, 640, 640), dtype=np.int8))


def test_pipeline_rejects_non_finite_values() -> None:
    detections = np.zeros((20, 6), dtype=np.float32)
    detections[0, 1] = np.nan

    pipeline = InferencePipeline(
        FakeRuntime([]),
        FakePostprocessor(detections),
    )

    with pytest.raises(ValueError, match="non-finite"):
        pipeline.detect(np.zeros((3, 640, 640), dtype=np.int8))
