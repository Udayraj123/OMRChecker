# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.barcode.lib.pyzbar import PyZBar
from src.algorithm.template.detection.text_field.detection import (
    ScanZoneTextDetection,
    TextFieldDetection,
)

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.detection import TextDetection


class BarcodeDetection(ScanZoneTextDetection):
    library = "PYZBAR"


class BarcodeFieldDetection(TextFieldDetection):
    text_detection_class = BarcodeDetection

    @override
    def read_text_detection(self, image_zone) -> TextDetection | None:
        return PyZBar.get_single_text_detection(image_zone, confidence_threshold=0.8)
