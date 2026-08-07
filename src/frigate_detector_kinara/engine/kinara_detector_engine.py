"""High-level detector engine."""

from __future__ import annotations

from numpy.typing import NDArray

from frigate_detector_kinara.pipeline.inference_pipeline import InferencePipeline
from frigate_detector_kinara.runtime import Tensor


class KinaraDetectorEngine:
    """Bridge between Frigate and the inference pipeline."""

    def __init__(self, pipeline: InferencePipeline) -> None:
        self._pipeline = pipeline

    @classmethod
    def from_model(
        cls,
        model_path: str,
        width: int,
        height: int,
    ) -> "KinaraDetectorEngine":
        """Create a detector engine from a compiled Kinara model.

        NOTE:
        This is currently a placeholder. The full implementation will
        construct the backend, runtime, postprocessor and inference
        pipeline automatically.
        """
        raise NotImplementedError(
            "Automatic engine construction is not implemented yet."
        )

    def detect(self, tensor: Tensor) -> NDArray:
        """Run one detection pass."""
        return self._pipeline.detect(tensor)
