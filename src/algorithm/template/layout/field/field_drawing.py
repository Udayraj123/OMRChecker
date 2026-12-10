# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.processors.constants import FieldDetectionType
from src.utils.drawing import DrawingUtils


def field_drawing_for(field) -> FieldDrawing:
    if field.field_detection_type == FieldDetectionType.BUBBLES_THRESHOLD:
        return BubbleFieldDrawing(field)
    return FieldDrawing(field)


class FieldDrawing:
    def __init__(self, field) -> None:
        self.field = field

    def draw_scan_boxes(self, marked_image, shifts, thickness_factor, border) -> None:
        field = self.field
        FieldDrawing.draw_scan_boxes_util(
            field, marked_image, shifts, thickness_factor, border
        )

    @staticmethod
    def draw_scan_boxes_util(
        field, marked_image, shifts, thickness_factor, border
    ) -> None:
        scan_boxes = field.scan_boxes
        for unit_bubble in scan_boxes:
            shifted_position = unit_bubble.get_shifted_position(shifts)
            dimensions = unit_bubble.dimensions
            DrawingUtils.draw_box(
                marked_image,
                shifted_position,
                dimensions,
                thickness_factor,
                border=border,
            )


class BubbleFieldDrawing(FieldDrawing):
    pass
