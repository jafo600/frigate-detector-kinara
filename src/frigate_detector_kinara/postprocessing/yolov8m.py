"""Postprocessing for two-output Kinara AraRT 3.0 YOLOv8 models."""

from dataclasses import dataclass

import cv2
import numpy as np

from frigate_detector_kinara.postprocessing.base import Detection


@dataclass
class YOLOv8mPostprocessor:
    model_width: int
    model_height: int
    scores_qn: float
    boxes_qn: float
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45

    def postprocess(
        self,
        heads: list[np.ndarray],
        *,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        original_width: int = 640,
        original_height: int = 640,
    ) -> list[Detection]:
        if len(heads) != 2:
            raise ValueError("YOLOv8m requires exactly two output tensors.")

        scores_raw, boxes_raw = heads

        if (
            scores_raw.ndim != 2
            or boxes_raw.ndim != 2
            or scores_raw.shape[0] != 80
            or boxes_raw.shape[0] != 4
            or scores_raw.shape[1] != boxes_raw.shape[1]
        ):
            raise ValueError("Unexpected YOLOv8m output tensor shapes.")

        confidence = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        iou = (
            self.iou_threshold
            if iou_threshold is None
            else iou_threshold
        )

        scores = scores_raw.astype(np.float32) * self.scores_qn
        classes = np.argmax(scores, axis=0)
        best_scores = np.max(scores, axis=0)

        selected = np.flatnonzero(best_scores >= confidence)
        if selected.size == 0:
            return []

        boxes = (
            boxes_raw[:, selected].astype(np.float32)
            * self.boxes_qn
        )
        cx, cy, width, height = boxes

        x1 = cx - width / 2
        y1 = cy - height / 2
        x2 = cx + width / 2
        y2 = cy + height / 2

        nms_boxes = np.column_stack(
            (x1, y1, x2 - x1, y2 - y1)
        ).tolist()

        keep = cv2.dnn.NMSBoxesBatched(
            nms_boxes,
            best_scores[selected].tolist(),
            classes[selected].astype(int).tolist(),
            confidence,
            iou,
        )

        scale_x = original_width / self.model_width
        scale_y = original_height / self.model_height

        detections = []
        for index in np.asarray(keep).reshape(-1):
            detections.append(
                Detection(
                    class_id=int(classes[selected[index]]),
                    score=float(best_scores[selected[index]]),
                    x1=float(np.clip(x1[index] * scale_x, 0, original_width - 1)),
                    y1=float(np.clip(y1[index] * scale_y, 0, original_height - 1)),
                    x2=float(np.clip(x2[index] * scale_x, 0, original_width - 1)),
                    y2=float(np.clip(y2[index] * scale_y, 0, original_height - 1)),
                )
            )

        return detections
