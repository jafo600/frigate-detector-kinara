"""Kinara Ara-2 image preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frigate_detector_kinara.preprocessing.base import (
    Frame,
    InputTensor,
    PreprocessResult,
)


def quantize_uint8(tensor: Frame) -> InputTensor:
    """Round x - 127.5 to nearest even and saturate directly to signed bytes."""
    # A 2D view avoids OpenCV interpreting the last axis as channels.
    plane = np.ascontiguousarray(tensor).reshape(-1, tensor.shape[-1])
    result = cv2.addWeighted(plane, 1.0, plane, 0.0, -127.5, dtype=cv2.CV_8S)
    return result.reshape(tensor.shape)


@dataclass(frozen=True, slots=True)
class KinaraPreprocessor:
    """Prepare BGR images for a Kinara Ara-2 int8 model."""

    width: int = 640
    height: int = 640

    def __post_init__(self) -> None:
        """Validate model input dimensions."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Model input dimensions must be positive.")

    def preprocess(self, frame: Frame) -> PreprocessResult:
        """Resize and quantize a BGR image to contiguous CHW int8."""
        return preprocess_image(
            frame,
            width=self.width,
            height=self.height,
        )


def preprocess_image(
    image: Frame,
    width: int = 640,
    height: int = 640,
) -> PreprocessResult:
    """Prepare a BGR image and retain scaling metadata."""
    if image is None or image.size == 0:
        raise ValueError("Image must not be empty.")

    if width <= 0 or height <= 0:
        raise ValueError("Model input dimensions must be positive.")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have HWC layout with three BGR channels.")

    original_height, original_width = image.shape[:2]

    resized = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_LINEAR,
    )

    if resized.dtype == np.uint8:
        quantized = quantize_uint8(resized)
    else:
        # Preserve the original conversion for other image depths.
        quantized = np.clip(
            np.rint(resized.astype(np.float32) - 127.5), -128, 127
        ).astype(np.int8)

    tensor: InputTensor = np.ascontiguousarray(
        np.transpose(quantized, (2, 0, 1)),
    )

    return PreprocessResult(
        tensor=tensor,
        original_width=original_width,
        original_height=original_height,
        scale_x=original_width / width,
        scale_y=original_height / height,
    )
