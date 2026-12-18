# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.barcode.interpretation import (
    BarcodeFieldInterpretation,
)
from src.algorithm.template.detection.text_field.interpretation_pass import (
    TextInterpretationPass,
)


class BarcodeInterpretationPass(TextInterpretationPass):
    field_interpretation_class = BarcodeFieldInterpretation
