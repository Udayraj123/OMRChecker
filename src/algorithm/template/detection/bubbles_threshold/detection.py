# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
from typing_extensions import override

from src.algorithm.template.detection.base.detection import FieldDetection
from src.algorithm.template.detection.bubbles_threshold.stats import MeanValueItem
from src.algorithm.template.layout.field.base import Field
from src.algorithm.template.layout.field.bubble_field import BubblesScanBox
from src.utils.parsing import default_dump


# TODO: merge with FieldInterpretation/BubbleInterpretation?
class BubbleMeanValue(MeanValueItem[BubblesScanBox]):
    def __init__(self, mean_value, unit_bubble: BubblesScanBox) -> None:
        super().__init__(mean_value, unit_bubble)

    def to_json(self):
        return {"mean_value": default_dump(self.mean_value)}


class FieldStdMeanValue(MeanValueItem[Field]):
    def __init__(self, field_bubble_means: list[BubbleMeanValue], field: Field) -> None:
        mean_value = float(np.std([item.mean_value for item in field_bubble_means]))

        super().__init__(mean_value, field)

    def to_json(self):
        return {"mean_value": default_dump(self.mean_value)}


class BubblesFieldDetection(FieldDetection):
    """Here we find the scan zone and perform the detection for the field at runtime."""

    # Note: run_detection is called from the parent constructor
    @override
    def run_detection(self, field, gray_image, _colored_image) -> None:
        self.field_bubble_means = []
        # TODO: populate local thresholds even in detection pass? (to enable multiple passes)

        for unit_bubble in field.scan_boxes:
            # TODO: cross/check mark detection support (#167)
            # detectCross(gray_image, rect) ? 0 : 255
            bubble_mean_value = self.read_bubble_mean_value(unit_bubble, gray_image)
            self.field_bubble_means.append(bubble_mean_value)

    @staticmethod
    def read_bubble_mean_value(unit_bubble: BubblesScanBox, gray_image):
        box_w, box_h = unit_bubble.bubble_dimensions
        x, y = unit_bubble.get_shifted_position()
        rect = [y, y + box_h, x, x + box_w]
        mean_value = cv2.mean(gray_image[rect[0] : rect[1], rect[2] : rect[3]], None)[0]  # pyright: ignore[reportIndexIssue]
        return BubbleMeanValue(mean_value, unit_bubble)
