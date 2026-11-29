# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field detection type to FieldBlock setup method.

Port scope: plain string comparisons and string results only, so the TS port can
transpile it. Keys must match FieldDetectionType and TemplateFileRunner.field_readers;
src/tests/port/test_field_dispatch.py enforces that.
"""

from __future__ import annotations


def setup_method_name(field_detection_type: str) -> str:
    """Setup method for a field detection type; empty string when unsupported."""
    if field_detection_type == "BUBBLES_THRESHOLD":
        return "setup_bubbles_field_block"
    if field_detection_type == "OCR":
        return "setup_ocr_field_block"
    if field_detection_type == "BARCODE_QR":
        return "setup_barcode_qr_field_block"
    return ""
