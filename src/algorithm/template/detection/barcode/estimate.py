# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field

SECONDS_PER_BARCODE_FIELD = 0.01


class BarcodeRunEstimate(FieldTypeRunEstimate):
    # pyzbar imports fine without the native zbar library, so probe the submodule.
    required_modules = ("pyzbar.pyzbar",)
    required_runtime_flags = ("supports_barcode",)

    @override
    def estimate_field_seconds(self, _field: Field, _compute_device: str) -> float:
        return SECONDS_PER_BARCODE_FIELD
