# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.barcode.interpretation_drawing import (
    BarcodeFieldInterpretationDrawing,
)
from src.algorithm.template.detection.text_field.interpretation import (
    TextFieldInterpretation,
)


class BarcodeFieldInterpretation(TextFieldInterpretation):
    detection_label = "Barcode"
    drawing_class = BarcodeFieldInterpretationDrawing
