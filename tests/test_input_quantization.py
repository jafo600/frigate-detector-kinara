"""Compare both input paths against the original float32 quantization."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from frigate_detector_kinara.preprocessing import preprocess_image
from frigate_detector_kinara.preprocessing.kinara import quantize_uint8


def reference(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x.astype(np.float32) - 127.5), -128, 127).astype(np.int8)


@pytest.fixture
def detector() -> object:
    # Exercise detect_raw without loading Frigate, the model or the SDK.
    with patch.dict(
        sys.modules,
        {
            "frigate.detectors.detection_api": SimpleNamespace(DetectionApi=object),
            "frigate_detector_kinara.frigate.config": SimpleNamespace(
                KinaraDetectorConfig=object
            ),
        },
    ):
        from frigate_detector_kinara.frigate.detectors.plugins.kinara import (
            KinaraDetector,
        )

        instance = KinaraDetector.__new__(KinaraDetector)
        instance._height = instance._width = 640
        instance._profiler = None
        instance._pipeline = Mock()
        return instance


def check_output(actual: np.ndarray, expected: np.ndarray) -> None:
    assert actual.dtype == np.int8
    assert actual.flags.c_contiguous
    assert np.array_equal(actual, expected)


def test_all_pixel_values() -> None:
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16)
    pixels.flags.writeable = False
    result = quantize_uint8(pixels)
    check_output(result, reference(pixels))
    assert np.array_equal(
        result.flat[[0, 1, 126, 127, 128, 129, 254, 255]],
        [-128, -126, -2, 0, 0, 2, 126, 127],
    )


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
def test_detector_input(detector, batch, strided, dtype) -> None:
    x = np.random.default_rng(42).integers(256, size=(3, 640, 640), dtype=np.uint8)
    x = x.view(dtype)
    if strided:
        x = x[:, :, ::-1]
    if batch:
        x = x[None]
    before = x.copy()
    expected = reference(before) if dtype == np.uint8 else before
    if dtype == np.uint8:
        check_output(quantize_uint8(x), expected)
    detector.detect_raw(x)
    prepared = detector._pipeline.detect.call_args.args[0]
    check_output(prepared, expected.reshape(3, 640, 640))
    assert np.array_equal(x, before)
    if dtype == np.int8 and not strided:
        assert np.shares_memory(prepared, x)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_image_input(dtype) -> None:
    image = np.random.default_rng(7).integers(256, size=(480, 800, 3), dtype=np.uint8)
    image = image.astype(dtype, copy=False)[:, ::-1]
    before = image.copy()
    resized = cv2.resize(before, (640, 640), interpolation=cv2.INTER_LINEAR)
    check_output(preprocess_image(image).tensor, reference(resized).transpose(2, 0, 1))
    assert np.array_equal(image, before)


@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ((2, 3, 640, 640), ValueError),
        ((640, 640, 3), ValueError),
        ((3, 640, 640), TypeError),
    ],
)
def test_invalid_detector_input(detector, shape, error) -> None:
    with pytest.raises(error):
        detector.detect_raw(np.zeros(shape, dtype=np.float32))
    detector._pipeline.detect.assert_not_called()
