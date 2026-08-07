"""Native Kinara detector plugin for Frigate."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from frigate.detectors.detection_api import DetectionApi

from ...config import KinaraDetectorConfig
from frigate_detector_kinara.pipeline.inference_pipeline import (
    InferencePipeline,
)
from frigate_detector_kinara.postprocessing.yolov8 import (
    YOLOv8Postprocessor,
)
from frigate_detector_kinara.runtime import AraRuntime
from frigate_detector_kinara.runtime.backend.dvapi_backend import (
    DvapiBackend,
)


class KinaraDetector(DetectionApi):
    """Native Kinara Ara-2 detector for Frigate."""

    type_key = "kinara"

    def __init__(self, detector_config: KinaraDetectorConfig) -> None:
        super().__init__(detector_config)

        self._width = detector_config.model.width
        self._height = detector_config.model.height

        backend = DvapiBackend(
            host=detector_config.host,
            port=detector_config.port,
            model_name=detector_config.model_name,
            sdk_root=detector_config.sdk_root,
            timeout_ms=detector_config.timeout_ms,
        )

        runtime = AraRuntime(backend)
        runtime.load_model(str(detector_config.model.path))

        postprocessor = YOLOv8Postprocessor(
            model_width=self._width,
            model_height=self._height,
        )

        self._runtime = runtime
        self._pipeline = InferencePipeline(
            runtime=runtime,
            postprocessor=postprocessor,
        )

    def detect_raw(
        self,
        tensor_input: NDArray[np.uint8] | NDArray[np.int8],
    ) -> NDArray[np.float32]:
        """Run inference for a tensor supplied by Frigate."""
        tensor = np.asarray(tensor_input)

        # Frigate normally supplies NCHW with a batch dimension:
        # (1, 3, height, width).
        if tensor.ndim == 4:
            if tensor.shape[0] != 1:
                raise ValueError(
                    "Kinara supports only batch size 1, "
                    f"received shape {tensor.shape}."
                )
            tensor = tensor[0]

        expected_shape = (3, self._height, self._width)

        if tensor.ndim != 3 or tensor.shape != expected_shape:
            raise ValueError(
                f"Kinara expected tensor shape {expected_shape} "
                f"or (1, {expected_shape[0]}, "
                f"{expected_shape[1]}, {expected_shape[2]}), "
                f"received {tensor.shape}."
            )

        if tensor.dtype == np.uint8:
            # Model expects signed int8. Convert pixel values:
            # uint8 0..255 -> approximately int8 -128..127.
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

        return self._pipeline.detect(prepared)

    def close(self) -> None:
        """Release the Kinara model and DVAPI session."""
        self._runtime.close()
