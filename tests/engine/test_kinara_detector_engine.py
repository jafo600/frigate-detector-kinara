import numpy as np

from frigate_detector_kinara.engine.kinara_detector_engine import (
    KinaraDetectorEngine,
)


class FakePipeline:
    def detect(self, tensor):
        return np.ones((20, 6), dtype=np.float32)


def test_engine_delegates_to_pipeline():
    engine = KinaraDetectorEngine(FakePipeline())

    result = engine.detect(None)

    assert result.shape == (20, 6)
    assert result.dtype == np.float32
