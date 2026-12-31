# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field

# CPU measured on 8 cores with cached models (import + load, readtext on 80px-600px crops);
# GPU figures are unmeasured guesses. The first run also downloads about 100 MB of models.
MODEL_LOAD_SECONDS_BY_DEVICE = {"cpu": 3.0, "cuda": 4.0, "mps": 4.0}
SECONDS_PER_OCR_FIELD_BY_DEVICE = {"cpu": 0.1, "cuda": 0.02, "mps": 0.05}


class OCRRunEstimate(FieldTypeRunEstimate):
    required_modules = ("easyocr",)
    required_runtime_flags = ("supports_ocr",)

    @override
    def get_compute_device(self) -> str:
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @override
    def estimate_warmup_seconds(self, compute_device: str) -> float:
        return MODEL_LOAD_SECONDS_BY_DEVICE[compute_device]

    @override
    def estimate_field_seconds(self, _field: Field, compute_device: str) -> float:
        return SECONDS_PER_OCR_FIELD_BY_DEVICE[compute_device]
