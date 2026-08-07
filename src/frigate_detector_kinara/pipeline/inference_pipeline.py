"""Reusable object-detection inference pipeline."""

from __future__ import annotations

from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

from frigate_detector_kinara.postprocessing.base import Postprocessor
from frigate_detector_kinara.runtime import AraRuntime, Tensor
from frigate_detector_kinara.utils.profiler import RuntimeProfiler


class InferencePipeline:
    """Run inference and convert raw outputs into Frigate results."""

    def __init__(
        self,
        runtime: AraRuntime,
        postprocessor: Postprocessor,
        profiler: RuntimeProfiler | None = None,
    ) -> None:
        self._runtime = runtime
        self._postprocessor = postprocessor
        self._profiler = profiler

    def detect(self, tensor: Tensor) -> NDArray[np.float32]:
        """Return detections in Frigate's 20x6 float32 format."""
        infer_started = perf_counter_ns()
        outputs = self._runtime.infer(tensor)

        if self._profiler is not None:
            self._profiler.record_ns(
                "infer",
                perf_counter_ns() - infer_started,
            )

        postprocess_started = perf_counter_ns()
        detections = self._postprocessor.postprocess(outputs)

        result = np.zeros((20, 6), dtype=np.float32)

        for index, detection in enumerate(detections[:20]):
            result[index] = (
                detection.class_id,
                detection.score,
                detection.y1 / tensor.shape[-2],
                detection.x1 / tensor.shape[-1],
                detection.y2 / tensor.shape[-2],
                detection.x2 / tensor.shape[-1],
            )

        result = np.ascontiguousarray(result)

        if self._profiler is not None:
            self._profiler.record_ns(
                "postprocess",
                perf_counter_ns() - postprocess_started,
            )

        return result
