# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import Any, override

from src.algorithm.template.detection.base.detection import TextDetection
from src.algorithm.template.detection.ocr.lib.text_ocr import TextOCR
from src.algorithm.template.detection.text_candidate import (
    TextCandidate,
    best_candidate,
    filter_candidates,
    sort_candidates,
)
from src.utils.logger import logger
from src.utils.math import MathUtils


class EasyOCR(TextOCR):
    reader: Any = None

    @staticmethod
    def initialize() -> Any:  # noqa: ANN401
        import easyocr  # noqa: PLC0415

        # this needs to run only once to load the model into memory
        EasyOCR.reader = easyocr.Reader(["en"], gpu=True)
        return EasyOCR.reader

    @override
    @staticmethod
    def get_all_text_detections(image, confidence_threshold=0.8, clear_whitespace=True):
        candidates = EasyOCR.read_texts_with_boxes(image, confidence_threshold)
        return [
            EasyOCR.convert_to_text_detection(
                candidate.box, candidate.text, candidate.confidence, clear_whitespace
            )
            for candidate in candidates
        ]

    @override
    @staticmethod
    def get_single_text_detection(
        image, confidence_threshold=0.8, clear_whitespace=True
    ):
        # TODO: support concatenating nearby boxes within a distance param? (concatenateWithinDistance, order: topLeftDiagonal)

        # We will currently rely on easyocr that it is able to cluster nearby texts despite font issues.
        candidate = best_candidate(EasyOCR.read_candidates(image), confidence_threshold)
        if candidate is None:
            return None

        return EasyOCR.convert_to_text_detection(
            candidate.box, candidate.text, candidate.confidence, clear_whitespace
        )

    @override
    @staticmethod
    def read_texts_with_boxes(image, confidence_threshold=0.8, sort_by_score=True):
        filtered = filter_candidates(
            EasyOCR.read_candidates(image), confidence_threshold
        )
        return sort_candidates(filtered) if sort_by_score else filtered

    @staticmethod
    def read_candidates(image) -> list[TextCandidate]:
        # The only library call: every read, with no threshold applied.
        reader = EasyOCR.reader
        if reader is None:
            logger.info("Initializing EasyOCR reader...")
            reader = EasyOCR.initialize()
        return [
            TextCandidate(text=text, box=box, polygon=box, confidence=score)
            for (box, text, score) in reader.readtext(image)
        ]

    @staticmethod
    def convert_to_text_detection(box, text, score, clear_whitespace):
        ordered_box, _ordered_indices = MathUtils.order_four_points(box)

        # Since easyocr doesn't return rotated rectangle, we pass box as the closest value.
        rotated_rect = ordered_box

        # Process to a cv2 printable text
        processed_text = TextOCR.normalize_text(text, clear_whitespace)

        return TextDetection(processed_text, ordered_box, rotated_rect, score)
