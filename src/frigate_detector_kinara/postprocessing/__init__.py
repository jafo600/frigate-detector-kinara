"""Postprocessing for Kinara inference."""

from frigate_detector_kinara.postprocessing.base import (
    Detection,
    Postprocessor,
)
from frigate_detector_kinara.postprocessing.yolov8 import (
    YOLOv8Postprocessor,
    decode_yolov8,
)

__all__ = [
    "Detection",
    "Postprocessor",
    "YOLOv8Postprocessor",
    "decode_yolov8",
]
