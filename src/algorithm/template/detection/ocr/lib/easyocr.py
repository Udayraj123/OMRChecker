# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import operator
from typing import Any

from typing_extensions import override

from src.algorithm.template.detection.base.detection import TextDetection
from src.algorithm.template.detection.ocr.lib.text_ocr import TextOCR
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
        filtered_texts_with_boxes = EasyOCR.read_texts_with_boxes(
            image, confidence_threshold, sort_by_score=True
        )
        return [
            EasyOCR.convert_to_text_detection(box, text, score, clear_whitespace)
            for (box, text, score) in filtered_texts_with_boxes
        ]

    @override
    @staticmethod
    def get_single_text_detection(
        image, confidence_threshold=0.8, clear_whitespace=True
    ):
        filtered_texts_with_boxes = EasyOCR.read_texts_with_boxes(
            image, confidence_threshold, sort_by_score=True
        )

        if len(filtered_texts_with_boxes) == 0:
            return None

        # TODO: support concatenating nearby boxes within a distance param? (concatenateWithinDistance, order: topLeftDiagonal)

        # We will currently rely on easyocr that it is able to cluster nearby texts despite font issues.
        box, text, score = filtered_texts_with_boxes[0]

        if score <= confidence_threshold:
            return None

        return EasyOCR.convert_to_text_detection(box, text, score, clear_whitespace)

    @override
    @staticmethod
    def read_texts_with_boxes(image, confidence_threshold=0.8, sort_by_score=True):
        # Lazy load the reader when needed
        reader = EasyOCR.reader
        if reader is None:
            logger.info("Initializing EasyOCR reader...")
            reader = EasyOCR.initialize()
        text_results = reader.readtext(image)
        if len(text_results) == 0:
            return []

        filtered_texts_with_boxes = [
            (box, text, score)
            for (box, text, score) in text_results
            if score >= confidence_threshold
        ]

        if sort_by_score:
            return sorted(
                filtered_texts_with_boxes, key=operator.itemgetter(2), reverse=True
            )
        return filtered_texts_with_boxes

    @staticmethod
    def convert_to_text_detection(box, text, score, clear_whitespace):
        ordered_box, _ordered_indices = MathUtils.order_four_points(box)

        # Since easyocr doesn't return rotated rectangle, we pass box as the closest value.
        rotated_rect = ordered_box

        # Process to a cv2 printable text
        processed_text = TextOCR.normalize_text(text, clear_whitespace)

        return TextDetection(processed_text, ordered_box, rotated_rect, score)
