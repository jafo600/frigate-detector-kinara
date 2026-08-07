"""Frigate configuration model for the Kinara detector."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from typing_extensions import Literal

from frigate.detectors.detector_config import BaseDetectorConfig


DETECTOR_KEY = "kinara"


class KinaraDetectorConfig(BaseDetectorConfig):
    """Configuration for the native Kinara detector."""

    type: Literal[DETECTOR_KEY]

    host: str = Field(
        default="127.0.0.1",
        title="Kinara proxy host",
    )
    port: int = Field(
        default=5000,
        ge=1,
        le=65535,
        title="Kinara proxy port",
    )
    sdk_root: Path = Field(
        default=Path("/opt/kinara"),
        title="Kinara SDK root directory",
    )
    model_name: str = Field(
        default="yolov8n",
        min_length=1,
        title="Kinara model name",
    )
    timeout_ms: int = Field(
        default=60_000,
        gt=0,
        title="Inference timeout in milliseconds",
    )
