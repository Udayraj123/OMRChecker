# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.ocr.detection import OCRFieldDetection
from src.algorithm.template.detection.text_field.detection_pass import (
    TextDetectionPass,
)

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.text_field import TextField


class OCRDetectionPass(TextDetectionPass):
    field_detection_class = OCRFieldDetection

    @override
    def get_field_detection(
        self, field: TextField, gray_image, colored_image
    ) -> OCRFieldDetection:
        return OCRFieldDetection(field, gray_image, colored_image, self.tuning_config)
