# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import TYPE_CHECKING, ClassVar, Self, override

from src.algorithm.template.detection.base.detection import (
    FieldDetection,
    TextDetection,
)
from src.utils.math import MathUtils
from src.utils.shapes import ShapeUtils

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.text_field import TextField


class ScanZoneTextDetection(TextDetection):
    """A text detection with points shifted from the scan zone to the whole image."""

    library: ClassVar[str]

    def __init__(
        self,
        scan_zone_rectangle,
        detected_text,
        bounding_box,
        rotated_rectangle,
        confident_score,
    ) -> None:
        self.scan_zone_rectangle = scan_zone_rectangle
        super().__init__(
            detected_text, bounding_box, rotated_rectangle, confident_score
        )

    @classmethod
    def create_from_scan_zone(
        cls, scan_zone_rectangle, text_detection: TextDetection
    ) -> Self:
        zone_start = scan_zone_rectangle[0]
        return cls(
            scan_zone_rectangle,
            text_detection.detected_text,
            MathUtils.shift_points_from_origin(zone_start, text_detection.bounding_box),
            MathUtils.shift_points_from_origin(
                zone_start, text_detection.rotated_rectangle
            ),
            text_detection.confident_score,
        )


class TextFieldDetection(FieldDetection):
    """Reads at most one text detection from the field's first scan zone."""

    text_detection_class: ClassVar[type[ScanZoneTextDetection]]

    def __init__(self, field: TextField, gray_image, colored_image) -> None:
        self.detections: list[ScanZoneTextDetection] = []
        super().__init__(field, gray_image, colored_image)

    @abstractmethod
    def read_text_detection(self, image_zone) -> TextDetection | None:
        raise NotImplementedError

    # Note: run_detection is called from the parent constructor
    @override
    def run_detection(self, field: TextField, gray_image, _colored_image) -> None:
        scan_box = field.scan_boxes[0]
        scan_zone_rectangle = scan_box.scan_zone_rectangle
        image_zone = ShapeUtils.extract_image_from_zone_rectangle(
            gray_image, scan_box.zone_description["label"], scan_zone_rectangle
        )
        text_detection = self.read_text_detection(image_zone)
        self.detections = (
            []
            if text_detection is None
            else [
                self.text_detection_class.create_from_scan_zone(
                    scan_zone_rectangle, text_detection
                )
            ]
        )
