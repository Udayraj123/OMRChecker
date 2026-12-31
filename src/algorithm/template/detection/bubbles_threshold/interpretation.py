# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure per-field reading: local threshold, attempted flags, multi-mark.

Port scope: plain values, lists and a frozen dataclass only. sheet_decisions and the
pipeline objects both call decide_field_marks, so the field decision has one definition.
"""

from dataclasses import dataclass

from src.algorithm.template.detection.bubbles_threshold.bubble_decisions import (
    decide_field_local_threshold,
    is_multi_marked,
)
from src.algorithm.template.detection.bubbles_threshold.bubble_interpretation import (
    classify_bubble,
)


@dataclass(frozen=True)
class FieldMarkResult:
    local_threshold: float
    local_max_jump: float
    attempted: list[bool]
    multi_marked: bool


def decide_field_marks(  # noqa: PLR0913
    field_means: list[float],
    field_std: float,
    outlier_threshold: float,
    file_fallback_threshold: float,
    min_jump: float,
    min_gap_two_bubbles: float,
    confident_jump_surplus: float,
) -> FieldMarkResult:
    local = decide_field_local_threshold(
        field_means,
        field_std,
        outlier_threshold,
        file_fallback_threshold,
        min_jump,
        min_gap_two_bubbles,
        confident_jump_surplus,
    )
    attempted = [
        classify_bubble(mean_value, local.threshold).is_attempted
        for mean_value in field_means
    ]
    return FieldMarkResult(
        local.threshold,
        local.max_jump,
        attempted,
        is_multi_marked(attempted),
    )
