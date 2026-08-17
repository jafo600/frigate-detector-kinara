"""Tests for YOLOv8 postprocessing."""

import numpy as np
import pytest

from frigate_detector_kinara.postprocessing import YOLOv8Postprocessor


def test_constructor_defaults() -> None:
    post = YOLOv8Postprocessor()

    assert post.confidence_threshold == 0.25
    assert post.iou_threshold == 0.45


def test_invalid_threshold() -> None:
    with pytest.raises(ValueError):
        YOLOv8Postprocessor(confidence_threshold=2.0)


def test_invalid_iou() -> None:
    with pytest.raises(ValueError):
        YOLOv8Postprocessor(iou_threshold=-0.1)


def test_invalid_dimensions() -> None:
    with pytest.raises(ValueError):
        YOLOv8Postprocessor(model_width=0)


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

def test_sigmoid_after_argmax_matches_full_sigmoid() -> None:
    logits = np.array(
        [
            [-10.0, -1.0, 0.0, 2.0],
            [5.0, 1.0, -3.0, 4.0],
            [-2.0, -2.5, -0.5, -1.0],
        ],
        dtype=np.float32,
    )

    full_scores = 1.0 / (1.0 + np.exp(-logits))

    full_class_ids = np.argmax(full_scores, axis=1)
    full_best_scores = full_scores[
        np.arange(full_scores.shape[0]),
        full_class_ids,
    ]

    optimized_class_ids = np.argmax(logits, axis=1)
    best_logits = logits[
        np.arange(logits.shape[0]),
        optimized_class_ids,
    ]
    optimized_best_scores = 1.0 / (
        1.0 + np.exp(-best_logits)
    )

    np.testing.assert_array_equal(
        optimized_class_ids,
        full_class_ids,
    )
    np.testing.assert_allclose(
        optimized_best_scores,
        full_best_scores,
        rtol=1e-6,
        atol=1e-6,
    )
