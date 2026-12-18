# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.barcode.detection import BarcodeFieldDetection
from src.algorithm.template.detection.text_field.detection_pass import (
    TextDetectionPass,
)


class BarcodeDetectionPass(TextDetectionPass):
    field_detection_class = BarcodeFieldDetection
