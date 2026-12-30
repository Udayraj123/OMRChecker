# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from types import SimpleNamespace

from src.algorithm.template.detection.barcode.lib.pyzbar import PyZBar
from src.algorithm.template.detection.barcode.lib.text_barcode import TextBarcode
from src.algorithm.template.detection.ocr.lib.easyocr import EasyOCR
from src.algorithm.template.detection.ocr.lib.text_ocr import TextOCR
from src.algorithm.template.detection.text_candidate import TextCandidate
from src.algorithm.template.detection.text_reader import TextReader


def test_ocr_and_barcode_readers_share_the_text_reader_base() -> None:
    assert issubclass(TextOCR, TextReader)
    assert issubclass(TextBarcode, TextReader)


def test_ocr_and_barcode_use_one_normaliser_implementation() -> None:
    assert TextOCR.normalize_text is TextReader.normalize_text
    assert TextBarcode.normalize_text is TextReader.normalize_text
    assert TextOCR.clean_text is TextReader.clean_text
    assert TextBarcode.filter_text is TextReader.filter_text


def test_shared_normaliser_strips_non_ascii_and_clips() -> None:
    assert TextReader.normalize_text("  Mé-42  ", clear_whitespace=True) == "M-42"
    assert TextReader.normalize_text("ABCDEF", max_length=3) == "ABC"


class FakeEasyReader:
    def __init__(self, results: list[object]) -> None:
        self.results = results

    def readtext(self, _image: object) -> list[object]:
        return self.results


def test_easyocr_reads_return_text_candidates_above_threshold(monkeypatch) -> None:
    box = [[0, 0], [10, 0], [10, 5], [0, 5]]
    monkeypatch.setattr(
        EasyOCR, "reader", FakeEasyReader([(box, "M", 0.92), (box, "x", 0.2)])
    )

    candidates = EasyOCR.read_texts_with_boxes(None, 0.8)

    assert candidates == [
        TextCandidate(text="M", box=box, polygon=box, confidence=0.92)
    ]


def test_pyzbar_reads_return_text_candidates_sorted_by_confidence(monkeypatch) -> None:
    def decoded(data: bytes, quality: float) -> SimpleNamespace:
        return SimpleNamespace(
            data=data,
            rect=SimpleNamespace(left=10, top=50, width=30, height=20),
            quality=quality,
            polygon=[
                SimpleNamespace(x=10, y=50),
                SimpleNamespace(x=40, y=50),
                SimpleNamespace(x=40, y=70),
            ],
        )

    monkeypatch.setattr(
        PyZBar,
        "decode_barcode",
        lambda _image: [decoded(b"low", 0.85), decoded(b"high", 0.95)],
    )

    candidates = PyZBar.read_texts_with_boxes(None, 0.8)

    assert [candidate.text for candidate in candidates] == ["high", "low"]
    assert candidates[0] == TextCandidate(
        text="high",
        box=[[10, 50], [40, 50], [40, 70], [10, 70]],
        polygon=[[10, 50], [40, 50], [40, 70]],
        confidence=0.95,
    )
