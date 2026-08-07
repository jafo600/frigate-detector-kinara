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

    # Kinara model expects signed int8:
    # uint8 pixels 0..255 are shifted to approximately -128..127.
    quantized = np.rint(
        resized.astype(np.float32) - 127.5,
    )
    quantized = np.clip(
        quantized,
        -128,
        127,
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
