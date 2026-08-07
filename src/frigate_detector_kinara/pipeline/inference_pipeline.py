"""Reusable object-detection inference pipeline."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from frigate_detector_kinara.postprocessing.base import Postprocessor
from frigate_detector_kinara.runtime import AraRuntime, Tensor


class InferencePipeline:
    """Run inference and convert raw outputs into detector results."""

    def __init__(
        self,
        runtime: AraRuntime,
        postprocessor: Postprocessor,
    ) -> None:
        self._runtime = runtime
        self._postprocessor = postprocessor

    def detect(self, tensor: Tensor) -> NDArray[np.float32]:
        """Run inference and return detections in Frigate's 20x6 float32 format."""
        outputs = self._runtime.infer(tensor)

        detections = self._postprocessor.postprocess(outputs)

        result = np.zeros((20, 6), dtype=np.float32)

        for i, det in enumerate(detections[:20]):
            result[i] = (
                det.class_id,
                det.score,
                det.y1,
                det.x1,
                det.y2,
                det.x2,
            )

        return np.ascontiguousarray(result)
