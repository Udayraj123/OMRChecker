# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import operator
from typing import TYPE_CHECKING, Any, override

from src.algorithm.template.detection.barcode.lib.text_barcode import TextBarcode
from src.algorithm.template.detection.base.detection import TextDetection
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
        filtered_texts_with_boxes = PyZBar.read_texts_with_boxes(
            image, confidence_threshold
        )
        return [
            PyZBar.convert_to_text_detection(
                box, text, score, polygon, clear_whitespace
            )
            for (box, text, score, polygon) in filtered_texts_with_boxes
        ]

    @override
    @staticmethod
    def get_single_text_detection(
        image, confidence_threshold=0.8, clear_whitespace=True
    ):
        filtered_texts_with_boxes = PyZBar.read_texts_with_boxes(
            image, confidence_threshold, sort_by_score=True
        )

        if len(filtered_texts_with_boxes) == 0:
            return None

        box, text, score, polygon = filtered_texts_with_boxes[0]
        if score <= confidence_threshold:
            return None

        return PyZBar.convert_to_text_detection(
            box, text, score, polygon, clear_whitespace
        )

    @staticmethod
    def parse_result_to_standard_form(result):
        rect = result.rect
        bounding_box = MathUtils.get_rectangle_points(
            rect.left, rect.top, rect.width, rect.height
        )
        detected_text = result.data.decode("utf-8", errors="replace")
        score = float(result.quality)
        rotated_rectangle = [[point.x, point.y] for point in result.polygon]

        return (bounding_box, detected_text, score, rotated_rectangle)

    @override
    @staticmethod
    def read_texts_with_boxes(image, confidence_threshold=0.8, sort_by_score=True):
        # Lazy loading
        decode_barcode = PyZBar.decode_barcode
        if decode_barcode is None:
            logger.info("Initializing PyZBar reader...")
            decode_barcode = PyZBar.initialize()

        text_results = decode_barcode(image)
        if len(text_results) == 0:
            return []

        filtered_texts_with_boxes = [
            PyZBar.parse_result_to_standard_form(result)
            for result in text_results
            if result.quality >= confidence_threshold
        ]

        if sort_by_score:
            return sorted(
                filtered_texts_with_boxes, key=operator.itemgetter(2), reverse=True
            )
        return filtered_texts_with_boxes

    @staticmethod
    def convert_to_text_detection(box, text, score, polygon, clear_whitespace):
        ordered_box, _ordered_indices = MathUtils.order_four_points(box)

        rotated_rect = polygon

        # Process to a cv2 printable text
        processed_text = TextBarcode.normalize_text(text, clear_whitespace)

        return TextDetection(processed_text, ordered_box, rotated_rect, score)
