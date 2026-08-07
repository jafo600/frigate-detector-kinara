"""Tests for YOLOv8 postprocessing."""

import numpy as np

from frigate_detector_kinara.postprocessing import YOLOv8Postprocessor


def test_constructor_defaults() -> None:
    post = YOLOv8Postprocessor()

    assert post.confidence_threshold == 0.25
    assert post.iou_threshold == 0.45


def test_invalid_threshold() -> None:
    try:
        YOLOv8Postprocessor(confidence_threshold=2.0)
    except ValueError:
        return

    assert False, "Expected ValueError"


def test_invalid_iou() -> None:
    try:
        YOLOv8Postprocessor(iou_threshold=-0.1)
    except ValueError:
        return

    assert False, "Expected ValueError"


def test_invalid_dimensions() -> None:
    try:
        YOLOv8Postprocessor(model_width=0)
    except ValueError:
        return

    assert False, "Expected ValueError"


def test_empty_outputs() -> None:
    post = YOLOv8Postprocessor()

    heads = [
        np.zeros((144, 80 * 80), dtype=np.int8),
        np.zeros((144, 40 * 40), dtype=np.int8),
        np.zeros((144, 20 * 20), dtype=np.int8),
    ]

    detections = post.postprocess(heads)

    assert detections == []


def test_single_detection() -> None:
    post = YOLOv8Postprocessor(
        confidence_threshold=0.1,
    )

    head0 = np.zeros(
        (144, 80 * 80),
        dtype=np.int8,
    )
    head1 = np.zeros(
        (144, 40 * 40),
        dtype=np.int8,
    )
    head2 = np.zeros(
        (144, 20 * 20),
        dtype=np.int8,
    )

    # Klasa 0 dla pierwszego punktu siatki.
    head0[64, 0] = 127

    detections = post.postprocess(
        [head0, head1, head2],
    )

    assert len(detections) >= 1

    detection = detections[0]

    assert detection.class_id == 0
    assert detection.score > 0.1
    assert detection.x2 > detection.x1
    assert detection.y2 > detection.y1
