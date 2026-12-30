# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.ocr.detection_pass import OCRDetectionPass
from src.algorithm.template.detection.ocr.interpretation_pass import (
    OCRInterpretationPass,
)
from src.algorithm.template.detection.text_field.file_runner import TextFileRunner
from src.processors.constants import FieldDetectionType


class OCRFileRunner(TextFileRunner):
    field_detection_type = FieldDetectionType.OCR
    detection_pass_class = OCRDetectionPass
    interpretation_pass_class = OCRInterpretationPass
