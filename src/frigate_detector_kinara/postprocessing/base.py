"""Postprocessing interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class Postprocessor(Protocol):
    def postprocess(
        self,
        heads: list[np.ndarray],
        *,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        original_width: int = 640,
        original_height: int = 640,
    ) -> list[Detection]:
        ...
