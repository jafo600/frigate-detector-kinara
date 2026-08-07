"""Tests for preprocessing interfaces."""

import numpy as np

from frigate_detector_kinara.preprocessing import (
    Preprocessor,
    PreprocessResult,
)


class FakePreprocessor:
    """Minimal structural implementation used by tests."""

    def preprocess(self, frame: np.ndarray) -> PreprocessResult:
        """Return a deterministic preprocessing result."""
        height, width = frame.shape[:2]
        tensor = np.ascontiguousarray(
            frame.transpose(2, 0, 1),
            dtype=np.int8,
        )
        return PreprocessResult(
            tensor=tensor,
            original_width=width,
            original_height=height,
            scale_x=1.0,
            scale_y=1.0,
        )


def test_structural_preprocessor_implementation() -> None:
    """A compatible class should satisfy the protocol."""
    assert isinstance(FakePreprocessor(), Preprocessor)
