# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import TYPE_CHECKING, Never, override

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_scan_box_origin,
    compute_shifted_position,
)
from src.utils.parsing import default_dump

if TYPE_CHECKING:
    from collections.abc import Sequence


class Field:
    """Container for a Field on the OMR i.e. a group of ScanBoxes with a collective field_label."""

    scan_boxes: Sequence[ScanBox]

    def __init__(  # noqa: PLR0913
        self,
        direction,
        empty_value,
        field_block,
        field_detection_type,
        field_label,
        origin,
    ) -> None:
        self.direction = direction
        self.empty_value = empty_value

        # reference to get shifts at runtime
        self.field_block = field_block

        self.field_detection_type = field_detection_type
        self.field_label = field_label
        self.id = f"{field_block.name}::{field_label}"
        self.name = field_label
        self.plot_bin_name = field_label

        self.origin = origin

        self.scan_boxes = []
        # Child class would populate scan_boxes
        self.setup_scan_boxes(field_block)

    @abstractmethod
    def setup_scan_boxes(self, field_block) -> Never:
        raise NotImplementedError

    def reset_all_shifts(self) -> None:
        # Note: no shifts needed at bubble level
        for bubble in self.scan_boxes:
            bubble.reset_shifts()

    @override
    def __str__(self) -> str:
        return self.id

    # Make the class serializable
    def to_json(self):
        return {
            key: default_dump(getattr(self, key))
            for key in [
                "id",
                "field_label",
                "field_detection_type",
                "direction",
                "scan_boxes",
            ]
        }


class ScanBox:
    """The smallest unit in the template layout.

    TODO: update docs.
    """

    def __init__(self, field_index, field: Field, origin, dimensions, margins) -> None:
        self.field_index = field_index
        self.dimensions = dimensions
        self.margins = margins
        self.origin = origin

        rounded = compute_scan_box_origin(LayoutPoint(origin[0], origin[1]))
        self.x = rounded.x
        self.y = rounded.y
        self.field = field
        self.field_label = field.field_label
        self.field_detection_type = field.field_detection_type
        self.name = f"{self.field_label}_{self.field_index}"

    @override
    def __str__(self) -> str:
        return self.name

    def reset_shifts(self) -> None:
        self.shifts = [0, 0]

    def get_shifted_position(self, shifts=None):
        if shifts is None:
            shifts = self.field.field_block.shifts
        shifted = compute_shifted_position(
            LayoutPoint(self.x + self.shifts[0], self.y + self.shifts[1]),
            LayoutPoint(shifts[0], shifts[1]),
        )
        return [shifted.x, shifted.y]

    # Make the class serializable
    def to_json(self):
        return {
            key: default_dump(getattr(self, key))
            for key in [
                "field_label",
                "field_detection_type",
                # for item_reference_name
                "name",
                "x",
                "y",
                "origin",
                "dimensions",
            ]
        }
