# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure per-field bubble decisions: attempted flags, marked values and multi-mark.

Port scope: plain values and lists only, no drawing or OpenCV.
Enforced by src/tests/architecture/port_conventions.py.
"""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003

from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    LocalThreshold,
    local_threshold,
)


def is_bubble_attempted(threshold: float, mean_value: float) -> bool:
    return threshold > mean_value


def decide_field_local_threshold(  # noqa: PLR0913
    field_means: Sequence[float],
    field_std: float,
    outlier_threshold: float,
    file_fallback_threshold: float,
    min_jump: float,
    min_gap_two_bubbles: float,
    confident_jump_surplus: float,
) -> LocalThreshold:
    no_outliers = field_std < outlier_threshold
    return local_threshold(
        field_means,
        file_fallback_threshold,
        no_outliers,
        min_jump,
        min_gap_two_bubbles,
        confident_jump_surplus,
    )


def marked_bubble_values(
    bubble_values: Sequence[str], attempted: Sequence[bool]
) -> list[str]:
    marked: list[str] = []
    for value, is_attempted in zip(bubble_values, attempted):  # noqa: B905
        if is_attempted is True:
            marked.append(value)
    return marked


def concatenate_marked_values(
    bubble_values: Sequence[str], attempted: Sequence[bool], empty_value: str
) -> str:
    marked = marked_bubble_values(bubble_values, attempted)
    if len(marked) == 0:
        return empty_value
    return "".join(marked)


def is_multi_marked(attempted: Sequence[bool]) -> bool:
    marked_flags = [flag for flag in attempted if flag is True]
    return len(marked_flags) > 1
