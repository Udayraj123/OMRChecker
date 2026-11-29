# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import override

from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field

SECONDS_PER_SCAN_BOX = 0.00005


class BubblesThresholdRunEstimate(FieldTypeRunEstimate):
    @override
    def estimate_field_seconds(self, field: Field, _compute_device: str) -> float:
        return len(field.scan_boxes) * SECONDS_PER_SCAN_BOX
