# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.ocr.interpretation import OCRFieldInterpretation
from src.algorithm.template.detection.text_field.interpretation_pass import (
    TextInterpretationPass,
)


class OCRInterpretationPass(TextInterpretationPass):
    field_interpretation_class = OCRFieldInterpretation
