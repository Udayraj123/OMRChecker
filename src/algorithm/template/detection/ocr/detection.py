# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.ocr.lib.easyocr import (
    EasyOCR,
    resolve_ocr_read_options,
)
from src.algorithm.template.detection.text_field.detection import (
    ScanZoneTextDetection,
    TextFieldDetection,
)

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.detection import TextDetection
    from src.algorithm.template.layout.field.text_field import TextField


class OCRDetection(ScanZoneTextDetection):
    library = "EASY_OCR"


class OCRFieldDetection(TextFieldDetection):
    text_detection_class = OCRDetection

    def __init__(
        self, field: TextField, gray_image, colored_image, tuning_config
    ) -> None:
        # Read by run_detection, which the parent constructor calls.
        self.read_options = resolve_ocr_read_options(tuning_config, field.field_block)
        super().__init__(field, gray_image, colored_image)

    @override
    def read_text_detection(self, image_zone) -> TextDetection | None:
        options = self.read_options
        return EasyOCR.get_single_text_detection(
            image_zone,
            confidence_threshold=options["confidence_threshold"],
            use_otsu=options["use_otsu"],
            upscale=options["upscale"],
            allowlist=options["allowlist"],
        )
