# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.barcode.detection_pass import BarcodeDetectionPass
from src.algorithm.template.detection.barcode.interpretation_pass import (
    BarcodeInterpretationPass,
)
from src.algorithm.template.detection.text_field.file_runner import TextFileRunner
from src.processors.constants import FieldDetectionType


class BarcodeFileRunner(TextFileRunner):
    field_detection_type = FieldDetectionType.BARCODE_QR
    detection_pass_class = BarcodeDetectionPass
    interpretation_pass_class = BarcodeInterpretationPass
