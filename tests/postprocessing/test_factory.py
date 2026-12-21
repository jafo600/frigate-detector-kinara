"""Tests for automatic Kinara postprocessor selection."""

from types import SimpleNamespace

import pytest

from frigate_detector_kinara.postprocessing.factory import create_postprocessor
from frigate_detector_kinara.postprocessing.yolov8 import YOLOv8Postprocessor
from frigate_detector_kinara.postprocessing.yolov8m import YOLOv8mPostprocessor


def output_param(nch, height, bpp, signed, qn):
    return SimpleNamespace(
        nch=nch,
        height=height,
        bpp=bpp,
        postprocess_param=SimpleNamespace(
            is_signed=signed,
            qn=qn,
        ),
    )


def test_selects_yolov8m_with_model_quantization():
    params = (
        output_param(80, 8400, 2, False, 1 / 65536),
        output_param(4, 8400, 2, True, 0.02007979340851307),
    )

    decoder = create_postprocessor(
        params, model_width=640, model_height=640
    )

    assert isinstance(decoder, YOLOv8mPostprocessor)
    assert decoder.scores_qn == pytest.approx(1 / 65536)
    assert decoder.boxes_qn == pytest.approx(0.02007979340851307)


def test_preserves_legacy_three_output_decoder():
    params = (
        output_param(1, 1, 1, True, 1),
        output_param(1, 1, 1, True, 1),
        output_param(1, 1, 1, True, 1),
    )

    decoder = create_postprocessor(
        params, model_width=640, model_height=640
    )

    assert isinstance(decoder, YOLOv8Postprocessor)


def test_rejects_unsupported_two_output_layout():
    params = (
        output_param(80, 8400, 2, True, 1 / 65536),
        output_param(4, 8400, 2, True, 0.02),
    )

    with pytest.raises(ValueError, match="Unsupported Kinara"):
        create_postprocessor(
            params, model_width=640, model_height=640
        )
