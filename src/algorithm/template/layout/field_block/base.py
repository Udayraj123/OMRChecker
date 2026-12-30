# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.algorithm.template.layout.field_block.dispatch import setup_method_name
from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_bounding_box_extent,
    compute_bounding_box_origin,
    compute_field_origins,
)
from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import default_dump, parse_fields

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field, ScanBox


class FieldBlock:
    def __init__(self, block_name, field_block_object, field_blocks_offset) -> None:
        self.name = block_name
        # TODO: Move plot_bin_name into child class
        self.plot_bin_name = block_name
        self.shifts = [0, 0]
        # OCR and barcode blocks have no bubble setup; bubble setup replaces this.
        self.alignment = {}
        self.setup_field_block(field_block_object, field_blocks_offset)
        self.generate_fields()

    def reset_all_shifts(self) -> None:
        self.shifts = [0, 0]
        for field in self.fields:
            field.reset_all_shifts()

    # Need this at runtime as we have allowed mutation of template via pre-processors
    def get_shifted_origin(self):
        origin, shifts = self.origin, self.shifts
        return [origin[0] + shifts[0], origin[1] + shifts[1]]

    # Make the class serializable
    def to_json(self):
        keys = [
            "bounding_box_dimensions",
            "empty_value",
            "fields",
            "name",
            "bounding_box_origin",
            # "shifted_origin",
            # "plot_bin_name",
        ]
        # Bubble-only props; OCR and barcode blocks omit them.
        if hasattr(self, "bubble_dimensions"):
            keys.insert(0, "bubble_dimensions")
        return {key: default_dump(getattr(self, key)) for key in keys}

    def setup_field_block(self, field_block_object, field_blocks_offset) -> None:
        # case mapping
        (
            direction,
            empty_value,
            field_detection_type,
            field_labels,
            labels_gap,
            origin,
        ) = map(
            field_block_object.get,
            [
                "direction",
                "emptyValue",
                "fieldDetectionType",
                "fieldLabels",
                "labelsGap",
                "origin",
            ],
        )

        self.direction = direction
        self.empty_value = empty_value
        self.allow_multi_marked = bool(field_block_object.get("allowMultiMarked", True))
        self.field_detection_type = field_detection_type
        self.labels_gap = labels_gap
        offset_x, offset_y = field_blocks_offset
        self.origin = [origin[0] + offset_x, origin[1] + offset_y]

        self.parsed_field_labels = parse_fields(
            f"Field Block Labels: {self.name}", field_labels
        )
        method_name = setup_method_name(field_detection_type)
        if not method_name:
            msg = f"Unsupported field detection type: {field_detection_type}"
            raise InputConfigurationError(msg)
        getattr(self, method_name)(field_block_object)

    # TODO: move into a BubblesFieldBlock class? But provision to allow multiple field detection types in future.
    def setup_bubbles_field_block(self, field_block_object) -> None:
        (
            alignment_object,
            bubble_dimensions,
            bubble_values,
            bubbles_gap,
            bubble_field_type,
        ) = map(
            field_block_object.get,
            [
                "alignment",
                "bubbleDimensions",
                "bubbleValues",
                "bubblesGap",
                "bubbleFieldType",
            ],
        )
        # Setup custom props
        self.bubble_dimensions = bubble_dimensions
        self.bubble_values = bubble_values
        self.bubbles_gap = bubbles_gap
        self.bubble_field_type = bubble_field_type

        # Setup alignment
        # TODO: copy defaults from template's maxDisplacement value
        self._merge_block_alignment(alignment_object)

    def _merge_block_alignment(self, alignment_object) -> None:
        if alignment_object is not None:
            self.alignment.update(alignment_object)

    def setup_ocr_field_block(self, field_block_object) -> None:
        self.scan_zone = field_block_object.get("scanZone")
        # Optional per-block overrides of config.ocr (same JSON keys).
        self.ocr = {
            key: field_block_object[key]
            for key in ("useOtsu", "upscale", "allowlist", "confidenceThreshold")
            if key in field_block_object
        }
        self._merge_block_alignment(field_block_object.get("alignment"))

    def setup_barcode_qr_field_block(self, field_block_object) -> None:
        self.scan_zone = field_block_object.get("scanZone")
        self._merge_block_alignment(field_block_object.get("alignment"))

    def generate_fields(
        self,
    ) -> None:
        # TODO: refactor this dependency
        field_block = self
        direction = self.direction
        empty_value = self.empty_value
        field_detection_type = self.field_detection_type

        field_class = TemplateFileRunner.field_readers[field_detection_type].field_class
        field_origins = [
            [point.x, point.y]
            for point in compute_field_origins(
                LayoutPoint(float(self.origin[0]), float(self.origin[1])),
                direction,
                self.labels_gap,
                len(self.parsed_field_labels),
            )
        ]
        self.fields: list[Field] = []
        for index in range(len(field_origins)):
            self.fields.append(
                field_class(
                    direction,
                    empty_value,
                    field_block,
                    field_detection_type,
                    self.parsed_field_labels[index],
                    field_origins[index],
                )
            )

        # TODO: validate for field block overflow outside template dimensions
        self.update_bounding_box()

    def update_bounding_box(self) -> None:
        all_scan_boxes: list[ScanBox] = []
        for field in self.fields:
            all_scan_boxes += field.scan_boxes
        origins = [LayoutPoint(box.origin[0], box.origin[1]) for box in all_scan_boxes]
        far_corners = [
            LayoutPoint(
                box.origin[0] + box.dimensions[0],
                box.origin[1] + box.dimensions[1],
            )
            for box in all_scan_boxes
        ]

        # TODO: see if shapely should be used for these
        box_origin = compute_bounding_box_origin(origins)
        self.bounding_box_origin = [box_origin.x, box_origin.y]

        # Note: we ignore the margins of the scan boxes when visualizing
        extent = compute_bounding_box_extent(origins, far_corners)
        self.bounding_box_dimensions = [round(extent.x, 2), round(extent.y, 2)]
