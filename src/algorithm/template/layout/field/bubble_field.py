# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import override

from src.algorithm.template.layout.field.base import Field, ScanBox
from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_bubble_origins,
)
from src.utils.constants import ZERO_MARGINS
from src.utils.parsing import default_dump


class BubbleField(Field):
    scan_boxes: list[BubblesScanBox]

    def __init__(  # noqa: PLR0913
        self,
        direction,
        empty_value,
        field_block,
        field_detection_type,
        field_label,
        origin,
    ) -> None:
        self.bubble_dimensions = field_block.bubble_dimensions
        self.bubble_values = field_block.bubble_values
        self.bubbles_gap = field_block.bubbles_gap
        self.bubble_field_type = field_block.bubble_field_type

        super().__init__(
            direction,
            empty_value,
            field_block,
            field_detection_type,
            field_label,
            origin,
        )

    @override
    def setup_scan_boxes(self, _field_block) -> None:
        bubble_origins = [
            [point.x, point.y]
            for point in compute_bubble_origins(
                LayoutPoint(self.origin[0], self.origin[1]),
                self.direction,
                self.bubbles_gap,
                len(self.bubble_values),
            )
        ]
        self.scan_boxes = [
            BubblesScanBox(
                field_index,
                self,
                bubble_origins[field_index],
                self.bubble_values[field_index],
            )
            for field_index in range(len(bubble_origins))
        ]


class BubblesScanBox(ScanBox):
    """(TODO: update docs).

    Container for a LayoutPoint Box on the OMR
    field_label is the point's property- field to which this point belongs to
    It can be used as a roll number column as well. (eg roll1)
    It can also correspond to a single digit of integer type Q (eg q5d1).
    """

    def __init__(self, field_index, field: BubbleField, origin, bubble_value) -> None:
        dimensions = field.bubble_dimensions
        margins = ZERO_MARGINS
        super().__init__(field_index, field, origin, dimensions, margins)
        self.bubble_field_type = field.bubble_field_type
        self.bubble_dimensions = field.bubble_dimensions

        self.shifts = [0, 0]
        self.bubble_value = bubble_value
        self.name = f"{self.field_label}_{self.bubble_value}"
        self.plot_bin_name = self.field_label

    # Make the class serializable
    @override
    def to_json(self):
        return {
            key: default_dump(getattr(self, key))
            for key in [
                "field_label",
                "bubble_value",
                # for item_reference_name
                "name",
                "x",
                "y",
                "origin",
                "dimensions",
                # "plot_bin_name",
                # "bubble_field_type",
                # "field_index",
                # "bubble_dimensions",
            ]
        }
