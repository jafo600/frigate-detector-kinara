"""Native Kinara detector plugin for Frigate."""

from __future__ import annotations

import logging
import os
from time import perf_counter_ns

import numpy as np
from frigate.detectors.detection_api import DetectionApi
from numpy.typing import NDArray

from frigate_detector_kinara.pipeline.inference_pipeline import (
    InferencePipeline,
)
from frigate_detector_kinara.postprocessing.factory import (
    create_postprocessor,
)
from frigate_detector_kinara.runtime import AraRuntime
from frigate_detector_kinara.runtime.backend.dvapi_backend import (
    DvapiBackend,
)
from frigate_detector_kinara.utils.profiler import RuntimeProfiler

from ...config import KinaraDetectorConfig

logger = logging.getLogger(__name__)

_PROFILE_TRUE_VALUES = {
    "1",
    "true",
    "yes",
    "on",
}


class KinaraDetector(DetectionApi):
    """Native Kinara Ara-2 detector for Frigate."""

    type_key = "kinara"

    def __init__(self, detector_config: KinaraDetectorConfig) -> None:
        super().__init__(detector_config)

        self._width = detector_config.model.width
        self._height = detector_config.model.height

        profile_enabled = (
            os.environ.get("KINARA_PROFILE", "")
            .strip()
            .lower()
            in _PROFILE_TRUE_VALUES
        )

        profiler: RuntimeProfiler | None = None

        if profile_enabled:
            interval = int(
                os.environ.get(
                    "KINARA_PROFILE_INTERVAL",
                    "100",
                )
            )

            profiler = RuntimeProfiler(
                logger=logger,
                interval=interval,
            )

            logger.info(
                "Kinara runtime profiling enabled; interval=%d",
                interval,
            )

        self._profiler = profiler

        backend = DvapiBackend(
            host=detector_config.host,
            port=detector_config.port,
            model_name=detector_config.model_name,
            sdk_root=detector_config.sdk_root,
            timeout_ms=detector_config.timeout_ms,
        )

        runtime = AraRuntime(backend)
        runtime.load_model(str(detector_config.model.path))

        postprocessor = create_postprocessor(
            backend.output_params,
            model_width=self._width,
            model_height=self._height,
        )

        logger.info(
            "Kinara selected postprocessor: %s",
            type(postprocessor).__name__,
        )

        self._runtime = runtime
        self._pipeline = InferencePipeline(
            runtime=runtime,
            postprocessor=postprocessor,
            profiler=profiler,
        )

    def detect_raw(
        self,
        tensor_input: NDArray[np.uint8] | NDArray[np.int8],
    ) -> NDArray[np.float32]:
        """Run inference for a tensor supplied by Frigate."""
        total_started = perf_counter_ns()
        prepare_started = perf_counter_ns()

        tensor = np.asarray(tensor_input)

        if tensor.ndim == 4:
            if tensor.shape[0] != 1:
                raise ValueError(
                    "Kinara supports only batch size 1, "
                    f"received shape {tensor.shape}."
                )

            tensor = tensor[0]

        expected_shape = (
            3,
            self._height,
            self._width,
        )

        if tensor.ndim != 3 or tensor.shape != expected_shape:
            raise ValueError(
                f"Kinara expected tensor shape {expected_shape} "
                f"or (1, {expected_shape[0]}, "
                f"{expected_shape[1]}, {expected_shape[2]}), "
                f"received {tensor.shape}."
            )

        if tensor.dtype == np.uint8:
            prepared = np.rint(
                tensor.astype(np.float32) - 127.5
            )

            prepared = np.clip(
                prepared,
                -128,
                127,
            ).astype(np.int8)

        elif tensor.dtype == np.int8:
            prepared = tensor

        else:
            raise TypeError(
                "Kinara expected uint8 or int8 input, "
                f"received {tensor.dtype}."
            )

        prepared = np.ascontiguousarray(prepared)

        if self._profiler is not None:
            self._profiler.record_ns(
                "prepare",
                perf_counter_ns() - prepare_started,
            )

        result = self._pipeline.detect(prepared)

        if self._profiler is not None:
            self._profiler.finish_sample(
                perf_counter_ns() - total_started
            )

        return result

    def close(self) -> None:
        """Release the Kinara model and DVAPI session."""
        self._runtime.close()
