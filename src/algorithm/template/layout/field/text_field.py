# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing_extensions import override

from src.algorithm.template.layout.field.base import Field, ScanBox
from src.algorithm.template.layout.field.field_drawing import FieldDrawing
from src.utils.parsing import default_dump
from src.utils.shapes import ShapeUtils


class TextField(Field):
    """A field read as text (OCR or barcode) from a single scan zone."""

    scan_boxes: list["TextScanBox"]

    @override
    def get_drawing_instance(self):
        return FieldDrawing(self)

    @override
    def setup_scan_boxes(self, field_block) -> None:
        # TODO: support for multiple scan zones per field (grid structure)
        field_index = 0
        scan_box = TextScanBox(
            field_index, self, field_block.origin, field_block.scan_zone
        )
        self.scan_boxes = [scan_box]

    # Make the class serializable
    @override
    def to_json(self):
        return {
            key: default_dump(getattr(self, key))
            for key in [
                "field_label",
                "direction",
                "scan_boxes",
            ]
        }


class TextScanBox(ScanBox):
    def __init__(self, field_index, field: TextField, origin, scan_zone) -> None:
        dimensions = scan_zone["dimensions"]
        margins = scan_zone["margins"]
        super().__init__(field_index, field, origin, dimensions, margins)
        self.zone_description = {"origin": origin, "label": self.name, **scan_zone}
        # Compute once for reuse
        self.scan_zone_rectangle = ShapeUtils.compute_scan_zone_rectangle(
            self.zone_description, include_margins=True
        )
