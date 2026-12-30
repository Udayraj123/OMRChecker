# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""OCR / barcode signal attrs: confidence and text length from scan-zone reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.algorithm.template.detection.signals.contract import register_signal_adapter
from src.processors.constants import FieldDetectionType

if TYPE_CHECKING:
    from src.algorithm.template.detection.template_file_runner import TemplateFileRunner


class _TextSignalAdapter:
    """Shared emit shape for produce-wave text readers (OCR and barcode)."""

    field_detection_type: str
    strategy_id: str

    def get_detection_attrs(self, detection: object) -> dict[str, object]:
        detections = getattr(detection, "detections", None)
        if not detections:
            # Always emit detected_text so factory3d OCR/barcode streams can
            # show a void marker when the reader found nothing.
            return {
                "strategy": self.strategy_id,
                "text_attempted": False,
                "detected_text": "",
            }
        scores = [float(item.confident_score) for item in detections]
        first = detections[0]
        text = str(getattr(first, "detected_text", "") or "")
        # Cap length so ndjson stays scrub-friendly; factory3d edge streams use this.
        clipped = text[:64]
        return {
            "strategy": self.strategy_id,
            "text_attempted": True,
            "confidence": round(scores[0], 4),
            "confidence_avg": round(sum(scores) / len(scores), 4),
            "text_len": len(text),
            "detected_text": clipped,
        }

    def get_interpretation_attrs(self, interpretation: object) -> dict[str, object]:
        """Produce-wave leaves: ensure detected_text is on the interpretation point."""
        text = ""
        getter = getattr(interpretation, "get_field_interpretation_string", None)
        if callable(getter):
            text = str(getter() or "")
        else:
            text = str(getattr(interpretation, "detected_text", "") or "")
        return {"detected_text": text[:64]}

    def reduce_attrs(
        self, template_file_runner: TemplateFileRunner
    ) -> dict[str, object]:
        del template_file_runner
        return {}


class OCRSignalAdapter(_TextSignalAdapter):
    field_detection_type = FieldDetectionType.OCR
    strategy_id = "ocr"


class BarcodeSignalAdapter(_TextSignalAdapter):
    field_detection_type = FieldDetectionType.BARCODE_QR
    strategy_id = "barcode"


register_signal_adapter(OCRSignalAdapter())
register_signal_adapter(BarcodeSignalAdapter())
