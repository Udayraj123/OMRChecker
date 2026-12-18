# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.ocr.lib.easyocr import EasyOCR
from src.algorithm.template.detection.text_field.detection import (
    ScanZoneTextDetection,
    TextFieldDetection,
)

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.detection import TextDetection


class OCRDetection(ScanZoneTextDetection):
    library = "EASY_OCR"


class OCRFieldDetection(TextFieldDetection):
    text_detection_class = OCRDetection

    @override
    def read_text_detection(self, image_zone) -> TextDetection | None:
        return EasyOCR.get_single_text_detection(image_zone, confidence_threshold=0.8)
