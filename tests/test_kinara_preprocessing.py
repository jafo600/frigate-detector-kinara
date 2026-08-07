"""Tests for Kinara image preprocessing."""

import numpy as np
import pytest

from frigate_detector_kinara.preprocessing import (
    KinaraPreprocessor,
    preprocess_image,
)


def test_preprocess_returns_chw_int8_contiguous_tensor() -> None:
    """A BGR frame should become a contiguous CHW int8 tensor."""
    frame = np.zeros((480, 800, 3), dtype=np.uint8)

    result = KinaraPreprocessor(width=640, height=640).preprocess(frame)

    assert result.tensor.shape == (3, 640, 640)
    assert result.tensor.dtype == np.int8
    assert result.tensor.flags.c_contiguous
    assert result.original_width == 800
    assert result.original_height == 480
    assert result.scale_x == pytest.approx(1.25)
    assert result.scale_y == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("pixel_value", "expected"),
    [
        (0, -128),
        (127, 0),
        (128, 0),
        (255, 127),
    ],
)
def test_quantization(pixel_value: int, expected: int) -> None:
    """Pixel values should be shifted into the signed int8 range."""
    frame = np.full((1, 1, 3), pixel_value, dtype=np.uint8)

    result = preprocess_image(frame, width=1, height=1)

    assert np.all(result.tensor == expected)


@pytest.mark.parametrize(
    "frame",
    [
        np.array([], dtype=np.uint8),
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 1), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
    ],
)
def test_invalid_image_is_rejected(frame: np.ndarray) -> None:
    """Empty or non-BGR images should be rejected."""
    with pytest.raises(ValueError):
        preprocess_image(frame)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 640),
        (640, 0),
        (-1, 640),
        (640, -1),
    ],
)
def test_invalid_model_dimensions_are_rejected(
    width: int,
    height: int,
) -> None:
    """Model dimensions must be positive."""
    with pytest.raises(ValueError):
        KinaraPreprocessor(width=width, height=height)
