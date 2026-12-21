"""Tests for the two-output AraRT 3.0 YOLOv8m decoder."""

import numpy as np
import pytest

from frigate_detector_kinara.postprocessing.yolov8m import (
    YOLOv8mPostprocessor,
)


def test_yolov8m_dequantizes_scores_and_boxes() -> None:
    """Quantized xywh boxes and class scores must produce detections."""
    scores = np.zeros((80, 8400), dtype=np.uint16)
    boxes = np.zeros((4, 8400), dtype=np.int16)

    scores[0, 0] = 49152
    boxes[:, 0] = [100, 200, 40, 80]

    decoder = YOLOv8mPostprocessor(
        model_width=640,
        model_height=640,
        scores_qn=1.0 / 65536.0,
        boxes_qn=1.0,
    )

    detections = decoder.postprocess([scores, boxes])

    assert len(detections) == 1
    detection = detections[0]

    assert detection.class_id == 0
    assert detection.score == pytest.approx(0.75)
    assert (detection.x1, detection.y1) == pytest.approx((80, 160))
    assert (detection.x2, detection.y2) == pytest.approx((120, 240))


def test_yolov8m_nms_preserves_different_classes() -> None:
    """NMS suppresses duplicate boxes only within the same class."""
    scores = np.zeros((80, 8400), dtype=np.uint16)
    boxes = np.zeros((4, 8400), dtype=np.int16)

    boxes[:, 0] = [200, 200, 100, 100]
    boxes[:, 1] = [200, 200, 100, 100]
    boxes[:, 2] = [200, 200, 100, 100]

    scores[0, 0] = 60000
    scores[0, 1] = 55000
    scores[1, 2] = 50000

    decoder = YOLOv8mPostprocessor(
        model_width=640,
        model_height=640,
        scores_qn=1.0 / 65536.0,
        boxes_qn=1.0,
    )

    detections = decoder.postprocess([scores, boxes])

    assert len(detections) == 2
    assert {d.class_id for d in detections} == {0, 1}
    assert sum(d.class_id == 0 for d in detections) == 1
