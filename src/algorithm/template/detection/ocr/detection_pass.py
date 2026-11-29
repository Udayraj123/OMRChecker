# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.ocr.detection import OCRFieldDetection
from src.algorithm.template.detection.text_field.detection_pass import (
    TextDetectionPass,
)


class OCRDetectionPass(TextDetectionPass):
    field_detection_class = OCRFieldDetection
