# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.interpretation import (
        FieldInterpretation,
    )


class FieldTypeMetrics:
    """Per-sheet metrics for one fieldDetectionType: field confidence and its image metrics section."""

    def calculate_field_confidence_metrics(
        self, _field_interpretation: FieldInterpretation, _tuning_config
    ) -> dict:
        return {}

    def get_image_metrics_section(self, _interpretation_aggregates_for_file) -> dict:
        return {}


def merge_image_metrics_sections(sections: list[dict]) -> dict:
    merged_sections: dict = {}
    for section in sections:
        shared_keys = merged_sections.keys() & section.keys()
        if shared_keys:
            msg = f"Image metrics sections share keys: {sorted(shared_keys)}"
            raise ValueError(msg)
        merged_sections.update(section)
    return merged_sections
