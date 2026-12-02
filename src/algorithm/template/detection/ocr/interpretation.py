# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.ocr.interpretation_drawing import (
    OCRFieldInterpretationDrawing,
)
from src.algorithm.template.detection.text_field.interpretation import (
    TextFieldInterpretation,
)


class OCRFieldInterpretation(TextFieldInterpretation):
    detection_label = "OCR"
    drawing_class = OCRFieldInterpretationDrawing
