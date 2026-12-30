# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bubble mean values and the per-field detection that reads them (the port's bubble detection).

Split out of objects.py so this module can be generated: its classes are flattened by
scripts/flatten_classes.py (see ts/port_modules.json), and the rest of objects.py is not ported.
"""

from __future__ import annotations

from typing import override

import cv2
from cv2.typing import MatLike  # noqa: TC002 - annotation only; python2ts emits no runtime import

from src.algorithm.template.detection.base.detection import FieldDetection
from src.algorithm.template.detection.bubbles_threshold.detection import (
    bubble_read_rect,
)
from src.algorithm.template.detection.bubbles_threshold.mean_value_with_source import (
    MeanValueWithSource,
)
from src.algorithm.template.layout.field.bubble_field import BubbleField, BubblesScanBox
from src.utils.checked_access import crop_region
from src.utils.parsing import default_dump

# Flatten targets for the port convention checks. ts/port_modules.json must list the same classes.
FLATTEN_CLASSES = ["BubblesFieldDetection", "BubbleMeanValue"]


# TODO: merge with FieldInterpretation/BubbleInterpretation?
class BubbleMeanValue(MeanValueWithSource[BubblesScanBox]):
    def __init__(self, mean_value: float, unit_bubble: BubblesScanBox) -> None:
        super().__init__(mean_value, unit_bubble)

    def to_json(self):
        return {"mean_value": default_dump(self.mean_value)}


class BubblesFieldDetection(FieldDetection):
    """Here we find the scan zone and perform the detection for the field at runtime."""

    def __init__(
        self, field: BubbleField, gray_image: MatLike, colored_image: MatLike
    ) -> None:
        self.field_bubble_means: list[BubbleMeanValue] = []
        super().__init__(field, gray_image, colored_image)

    # Note: run_detection is called from the parent constructor
    @override
    def run_detection(
        self, field: BubbleField, gray_image: MatLike, _colored_image: MatLike
    ) -> None:
        # TODO: populate local thresholds even in detection pass? (to enable multiple passes)
        # TODO: cross/check mark detection support (#167)
        # detectCross(gray_image, rect) ? 0 : 255
        bubble_means = [
            self.read_bubble_mean_value(unit_bubble, gray_image)
            for unit_bubble in field.scan_boxes
        ]
        self.field_bubble_means: list[BubbleMeanValue] = bubble_means

    @staticmethod
    def read_bubble_mean_value(
        unit_bubble: BubblesScanBox, gray_image: MatLike
    ) -> BubbleMeanValue:
        box_w, box_h = unit_bubble.bubble_dimensions
        x, y = unit_bubble.get_shifted_position()
        rect = bubble_read_rect(box_w, box_h, x, y)
        mean_value, _green, _red, _alpha = cv2.mean(
            crop_region(
                gray_image,
                int(rect.row_start),
                int(rect.row_end),
                int(rect.col_start),
                int(rect.col_end),
            ),
            None,
        )
        return BubbleMeanValue(mean_value, unit_bubble)
