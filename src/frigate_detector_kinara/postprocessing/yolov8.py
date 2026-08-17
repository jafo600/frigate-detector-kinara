"""YOLOv8 postprocessing for the Kinara Ara-2 model."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frigate_detector_kinara.postprocessing.base import Detection

# Współczynniki kwantyzacji wyznaczone dla używanego modelu YOLOv8n.
HEAD_SCALE = (0.18986821, 0.18702562, 0.24998530)
HEAD_OFFSET = (-4.450817, -9.476593, -18.367413)

STRIDES = (8, 16, 32)
NUM_CLASSES = 80
REG_MAX = 16
MODEL_WIDTH = 640
MODEL_HEIGHT = 640


@dataclass(frozen=True, slots=True)
class YOLOv8Postprocessor:
    """Decode raw YOLOv8 output heads."""

    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    model_width: int = MODEL_WIDTH
    model_height: int = MODEL_HEIGHT

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError(
                "Confidence threshold must be between 0 and 1."
            )

        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError(
                "IoU threshold must be between 0 and 1."
            )

        if self.model_width <= 0 or self.model_height <= 0:
            raise ValueError("Model dimensions must be positive.")

    def postprocess(
        self,
        heads: list[np.ndarray],
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        original_width: int = 640,
        original_height: int = 640,
    ) -> list[Detection]:
        return decode_yolov8(
            heads,
            confidence_threshold=(
                self.confidence_threshold
                if confidence_threshold is None
                else confidence_threshold
            ),
            iou_threshold=(
                self.iou_threshold
                if iou_threshold is None
                else iou_threshold
            ),
            original_width=original_width,
            original_height=original_height,
            model_width=self.model_width,
            model_height=self.model_height,
        )


def _softmax(
    values: np.ndarray,
    axis: int,
) -> np.ndarray:
    shifted = values - np.max(
        values,
        axis=axis,
        keepdims=True,
    )
    exponentials = np.exp(shifted)

    return exponentials / np.sum(
        exponentials,
        axis=axis,
        keepdims=True,
    )


def _decode_head(
    raw: np.ndarray,
    head_index: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    expected_channels = 4 * REG_MAX + NUM_CLASSES

    if raw.ndim != 2 or raw.shape[0] != expected_channels:
        raise ValueError(
            f"Invalid output head shape: {raw.shape}; "
            f"expected ({expected_channels}, points)."
        )

    dequantized = (
        raw.astype(np.float32) * HEAD_SCALE[head_index]
        + HEAD_OFFSET[head_index]
    )

    box_logits = dequantized[: 4 * REG_MAX]
    class_logits = dequantized[
        4 * REG_MAX : 4 * REG_MAX + NUM_CLASSES
    ]

    points = raw.shape[1]
    side = round(points**0.5)

    if side * side != points:
        raise ValueError(
            "Output point count does not form a square grid: "
            f"{points}."
        )

    box_logits = box_logits.reshape(
        4,
        REG_MAX,
        points,
    )

    box_probabilities = _softmax(
        box_logits,
        axis=1,
    )

    bins = np.arange(
        REG_MAX,
        dtype=np.float32,
    ).reshape(1, REG_MAX, 1)

    distances = np.sum(
        box_probabilities * bins,
        axis=1,
    )


    grid_y, grid_x = np.meshgrid(
        np.arange(side, dtype=np.float32),
        np.arange(side, dtype=np.float32),
        indexing="ij",
    )

    center_x = (grid_x.reshape(-1) + 0.5) * stride
    center_y = (grid_y.reshape(-1) + 0.5) * stride

    left = distances[0] * stride
    top = distances[1] * stride
    right = distances[2] * stride
    bottom = distances[3] * stride

    boxes = np.stack(
        [
            center_x - left,
            center_y - top,
            center_x + right,
            center_y + bottom,
        ],
        axis=1,
    )

    return boxes, class_logits.T


def decode_yolov8(
    heads: list[np.ndarray],
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    original_width: int = 640,
    original_height: int = 640,
    model_width: int = MODEL_WIDTH,
    model_height: int = MODEL_HEIGHT,
) -> list[Detection]:
    """Decode YOLOv8 heads and scale boxes to source-image coordinates."""
    if len(heads) != 3:
        raise ValueError(
            f"Expected 3 output heads, received {len(heads)}."
        )

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError(
            "Confidence threshold must be between 0 and 1."
        )

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(
            "IoU threshold must be between 0 and 1."
        )

    if original_width <= 0 or original_height <= 0:
        raise ValueError(
            "Original image dimensions must be positive."
        )

    if model_width <= 0 or model_height <= 0:
        raise ValueError(
            "Model dimensions must be positive."
        )

    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_classes: list[np.ndarray] = []

    for head_index, (head, stride) in enumerate(
        zip(heads, STRIDES, strict=True)
    ):
        boxes, class_logits = _decode_head(
            head,
            head_index,
            stride,
        )
        class_ids = np.argmax(
            class_logits,
            axis=1,
        )
        best_logits = class_logits[
            np.arange(class_logits.shape[0]),
            class_ids,
        ]
        best_scores = 1.0 / (
            1.0 + np.exp(-best_logits)
        )
        mask = best_scores >= confidence_threshold

        if not np.any(mask):
            continue

        all_boxes.append(boxes[mask])
        all_scores.append(best_scores[mask])
        all_classes.append(class_ids[mask])

    if not all_boxes:
        return []

    boxes = np.concatenate(
        all_boxes,
        axis=0,
    )
    scores = np.concatenate(
        all_scores,
        axis=0,
    )
    classes = np.concatenate(
        all_classes,
        axis=0,
    )

    boxes_xywh = np.column_stack(
        [
            boxes[:, 0],
            boxes[:, 1],
            boxes[:, 2] - boxes[:, 0],
            boxes[:, 3] - boxes[:, 1],
        ]
    )

    keep = cv2.dnn.NMSBoxes(
        bboxes=boxes_xywh.tolist(),
        scores=scores.tolist(),
        score_threshold=confidence_threshold,
        nms_threshold=iou_threshold,
    )

    if len(keep) == 0:
        return []

    scale_x = original_width / float(model_width)
    scale_y = original_height / float(model_height)

    detections: list[Detection] = []

    for index in np.asarray(keep).reshape(-1):
        x1, y1, x2, y2 = boxes[index]

        scaled_x1 = float(
            np.clip(
                x1 * scale_x,
                0,
                original_width - 1,
            )
        )
        scaled_y1 = float(
            np.clip(
                y1 * scale_y,
                0,
                original_height - 1,
            )
        )
        scaled_x2 = float(
            np.clip(
                x2 * scale_x,
                0,
                original_width - 1,
            )
        )
        scaled_y2 = float(
            np.clip(
                y2 * scale_y,
                0,
                original_height - 1,
            )
        )

        detections.append(
            Detection(
                class_id=int(classes[index]),
                score=float(scores[index]),
                x1=scaled_x1,
                y1=scaled_y1,
                x2=scaled_x2,
                y2=scaled_y2,
            )
        )

    return detections
