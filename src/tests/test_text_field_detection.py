# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pytest

from src.algorithm.template.detection.barcode.interpretation_drawing import (
    BarcodeFieldInterpretationDrawing,
)
from src.algorithm.template.detection.barcode.lib.pyzbar import PyZBar
from src.algorithm.template.detection.barcode.lib.text_barcode import TextBarcode
from src.algorithm.template.detection.base.detection import TextDetection
from src.algorithm.template.detection.ocr.interpretation_drawing import (
    OCRFieldInterpretationDrawing,
)
from src.algorithm.template.detection.ocr.lib.easyocr import EasyOCR
from src.algorithm.template.detection.ocr.lib.text_ocr import TextOCR
from src.tests.utils import extract_output_data, run_entry_point

if TYPE_CHECKING:
    from collections.abc import Callable

TEXT_FIELDS_SAMPLE = Path("samples/experimental/5-ocr")
ZONE_BOX = [[2, 2], [30, 2], [30, 20], [2, 20]]


class ZBarRect(NamedTuple):
    left: int
    top: int
    width: int
    height: int


class ZBarPoint(NamedTuple):
    x: int
    y: int


class ZBarDecoded(NamedTuple):
    data: bytes
    rect: ZBarRect
    quality: float
    polygon: list[ZBarPoint]


def build_zbar_result(data: bytes, quality: float) -> ZBarDecoded:
    return ZBarDecoded(
        data=data,
        rect=ZBarRect(left=10, top=50, width=30, height=20),
        quality=quality,
        polygon=[ZBarPoint(10, 50), ZBarPoint(40, 50), ZBarPoint(40, 70)],
    )


@pytest.mark.parametrize("text_class", [TextOCR, TextBarcode])
def test_postprocess_text_keeps_whitespace_by_default(text_class) -> None:
    assert text_class.normalize_text("  ab  cd ") == "ab  cd"


@pytest.mark.parametrize("text_class", [TextOCR, TextBarcode])
def test_postprocess_text_applies_charset_and_max_length(text_class) -> None:
    processed_text = text_class.normalize_text(
        "a1  b2c3", clear_whitespace=True, max_length=3, charset=set("abc ")
    )
    assert processed_text == "a b"


def test_pyzbar_parses_left_top_rect_and_decodes_bytes() -> None:
    bounding_box, detected_text, score, _polygon = PyZBar.parse_result_to_standard_form(
        build_zbar_result(b"ROLL-42", 1.0)
    )
    assert bounding_box == [[10, 50], [40, 50], [40, 70], [10, 70]]
    assert detected_text == "ROLL-42"
    assert score == 1.0


def test_pyzbar_sorts_detections_by_score(monkeypatch) -> None:
    decoded_results = [
        build_zbar_result(b"ZZZ-low", 0.85),
        build_zbar_result(b"AAA-high", 0.95),
    ]
    monkeypatch.setattr(PyZBar, "decode_barcode", lambda _image: decoded_results)
    detected_texts = [
        text for _box, text, _score, _polygon in PyZBar.read_texts_with_boxes(None)
    ]
    assert detected_texts == ["AAA-high", "ZZZ-low"]


class RecordingEvaluationConfig:
    def __init__(self) -> None:
        self.is_field_marked_calls: list[object] = []

    def get_evaluation_meta_for_question(
        self, _question_meta, is_field_marked, _image_type
    ):
        self.is_field_marked_calls.append(is_field_marked)
        return ("", (0, 0, 0), (0, 0, 0), 1)


@pytest.mark.parametrize(
    "drawing_class",
    [OCRFieldInterpretationDrawing, BarcodeFieldInterpretationDrawing],
)
def test_text_field_drawing_passes_attempt_flag_for_bonus_question(
    drawing_class,
) -> None:
    text_detection = SimpleNamespace(bounding_box=[[5, 5], [25, 5], [25, 15], [5, 15]])
    field_interpretation = SimpleNamespace(
        interpretations=[SimpleNamespace(text_detection=text_detection)],
        is_attempted=False,
        get_field_interpretation_string=lambda: "",
    )
    drawing = drawing_class.__new__(drawing_class)
    drawing.field = SimpleNamespace(field_label="roll")
    drawing.field_interpretation = field_interpretation
    evaluation_config = RecordingEvaluationConfig()
    evaluation_meta = {"questions_meta": {"roll": {"bonus_type": "BONUS_FOR_ALL"}}}

    drawing.draw_field_interpretation(
        np.zeros((40, 40), dtype=np.uint8),
        "GRAYSCALE",
        evaluation_meta,
        evaluation_config,
    )

    assert evaluation_config.is_field_marked_calls == [False]


def create_fake_text_reader(text: str | None) -> Callable[..., TextDetection | None]:
    def read_single_text(_image_zone, **_options) -> TextDetection | None:
        if text is None:
            return None
        return TextDetection(text, ZONE_BOX, ZONE_BOX, 0.95)

    return read_single_text


def run_text_fields_sample(
    mocker, output_dir: Path, ocr_text: str | None, barcode_text: str | None
) -> dict[str, str]:
    mocker.patch.object(
        EasyOCR, "get_single_text_detection", create_fake_text_reader(ocr_text)
    )
    mocker.patch.object(
        PyZBar, "get_single_text_detection", create_fake_text_reader(barcode_text)
    )
    run_entry_point(TEXT_FIELDS_SAMPLE, output_dir)
    (results_path,) = output_dir.joinpath("Results").glob("Results_*.csv")
    (row,) = extract_output_data(results_path).to_dict("records")
    return row


def test_text_fields_read_and_score_with_fake_readers(tmp_path, mocker) -> None:
    row = run_text_fields_sample(
        mocker, tmp_path / "correct", ocr_text="M", barcode_text="BC-42"
    )
    wrong_row = run_text_fields_sample(
        mocker, tmp_path / "wrong", ocr_text="Z", barcode_text="BC-42"
    )

    assert row["OCR_BOOKLET_CODE"] == "M"
    assert row["BARCODE"] == "BC-42"
    assert float(row["score"]) - float(wrong_row["score"]) == 3
    assert tmp_path.joinpath("correct", "CheckedOMRs", "omr-1.jpg").exists()


def test_text_fields_without_detections_are_empty(tmp_path, mocker) -> None:
    row = run_text_fields_sample(mocker, tmp_path, ocr_text=None, barcode_text=None)

    assert row["OCR_BOOKLET_CODE"] == ""
    assert row["BARCODE"] == ""
    assert tmp_path.joinpath("CheckedOMRs", "omr-1.jpg").exists()
