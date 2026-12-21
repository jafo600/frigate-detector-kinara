"""Select a YOLOv8 decoder using Kinara model output metadata."""

from typing import Any

from frigate_detector_kinara.postprocessing.yolov8 import YOLOv8Postprocessor
from frigate_detector_kinara.postprocessing.yolov8m import YOLOv8mPostprocessor


def create_postprocessor(
    output_params: tuple[Any, ...],
    *,
    model_width: int,
    model_height: int,
) -> YOLOv8Postprocessor | YOLOv8mPostprocessor:
    """Select the decoder matching the loaded model's output layout."""
    if len(output_params) == 3:
        return YOLOv8Postprocessor(
            model_width=model_width,
            model_height=model_height,
        )

    if len(output_params) == 2:
        scores, boxes = output_params

        if (
            scores.nch == 80
            and scores.height == 8400
            and boxes.nch == 4
            and boxes.height == 8400
            and scores.bpp == 2
            and boxes.bpp == 2
            and not scores.postprocess_param.is_signed
            and boxes.postprocess_param.is_signed
        ):
            return YOLOv8mPostprocessor(
                model_width=model_width,
                model_height=model_height,
                scores_qn=float(scores.postprocess_param.qn),
                boxes_qn=float(boxes.postprocess_param.qn),
            )

    raise ValueError(
        "Unsupported Kinara model output layout: "
        + str(
            [
                (p.nch, p.height, p.bpp)
                for p in output_params
            ]
        )
    )
