# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, Any, override

from src.algorithm.template.detection.barcode.lib.text_barcode import TextBarcode
from src.algorithm.template.detection.base.detection import TextDetection
from src.algorithm.template.detection.text_candidate import (
    TextCandidate,
    best_candidate,
    filter_candidates,
    sort_candidates,
)
from src.utils.logger import logger
from src.utils.math import MathUtils

if TYPE_CHECKING:
    from collections.abc import Callable


class PyZBar(TextBarcode):
    decode_barcode: Callable[[Any], list[Any]] | None = None

    @staticmethod
    def initialize() -> Callable[[Any], list[Any]]:
        from pyzbar.pyzbar import decode as decode_barcode  # noqa: PLC0415

        PyZBar.decode_barcode = decode_barcode
        return decode_barcode

    @override
    @staticmethod
    def get_all_text_detections(image, confidence_threshold=0.8, clear_whitespace=True):
        candidates = PyZBar.read_texts_with_boxes(image, confidence_threshold)
        return [
            PyZBar.convert_to_text_detection(
                candidate.box,
                candidate.text,
                candidate.confidence,
                candidate.polygon,
                clear_whitespace,
            )
            for candidate in candidates
        ]

    @override
    @staticmethod
    def get_single_text_detection(
        image, confidence_threshold=0.8, clear_whitespace=True
    ):
        candidate = best_candidate(PyZBar.read_candidates(image), confidence_threshold)
        if candidate is None:
            return None

        return PyZBar.convert_to_text_detection(
            candidate.box,
            candidate.text,
            candidate.confidence,
            candidate.polygon,
            clear_whitespace,
        )

    @staticmethod
    def parse_result_to_standard_form(result) -> TextCandidate:
        rect = result.rect
        bounding_box = MathUtils.get_rectangle_points(
            rect.left, rect.top, rect.width, rect.height
        )
        detected_text = result.data.decode("utf-8", errors="replace")
        score = float(result.quality)
        rotated_rectangle = [[point.x, point.y] for point in result.polygon]

        return TextCandidate(
            text=detected_text,
            box=bounding_box,
            polygon=rotated_rectangle,
            confidence=score,
        )

    @override
    @staticmethod
    def read_texts_with_boxes(image, confidence_threshold=0.8, sort_by_score=True):
        filtered = filter_candidates(
            PyZBar.read_candidates(image), confidence_threshold
        )
        return sort_candidates(filtered) if sort_by_score else filtered

    @staticmethod
    def read_candidates(image) -> list[TextCandidate]:
        # The only library call: every decoded result, with no threshold applied.
        decode_barcode = PyZBar.decode_barcode
        if decode_barcode is None:
            logger.info("Initializing PyZBar reader...")
            decode_barcode = PyZBar.initialize()
        return [
            PyZBar.parse_result_to_standard_form(result)
            for result in decode_barcode(image)
        ]

    @staticmethod
    def convert_to_text_detection(box, text, score, polygon, clear_whitespace):
        ordered_box, _ordered_indices = MathUtils.order_four_points(box)

        rotated_rect = polygon

        # Process to a cv2 printable text
        processed_text = TextBarcode.normalize_text(text, clear_whitespace)

        return TextDetection(processed_text, ordered_box, rotated_rect, score)
