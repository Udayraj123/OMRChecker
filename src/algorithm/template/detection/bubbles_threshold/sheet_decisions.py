# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure sheet-level bubble decisions: file thresholds, then the answer for each field.

Port scope: plain values, lists and @dataclass results only, no drawing or OpenCV.
Enforced by src/tests/architecture/port_conventions.py. The file-level thresholds live in
interpretation_pass.py and the per-field reading in interpretation.py; this module composes them.
"""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003
from dataclasses import dataclass

from src.algorithm.template.detection.bubbles_threshold.bubble_decisions import (
    concatenate_marked_values,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation import (
    decide_field_marks,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    SheetThresholding,
    file_thresholds,
)
from src.algorithm.template.detection.bubbles_threshold.stats import mean_value_std


@dataclass(frozen=True)
class FieldMeans:
    label: str
    bubble_values: list[str]
    means: list[float]


@dataclass(frozen=True)
class FieldDecision:
    label: str
    means: list[float]
    attempted: list[bool]
    field_threshold: float
    value: str
    is_multi_marked: bool


@dataclass(frozen=True)
class SheetDecisions:
    fallback_threshold: float
    outlier_threshold: float
    fields: list[FieldDecision]


def decide_field(
    field: FieldMeans,
    outlier_threshold: float,
    fallback: float,
    thresholding: SheetThresholding,
    empty_value: str,
) -> FieldDecision:
    reading = decide_field_marks(
        field.means,
        mean_value_std(field.means),
        outlier_threshold,
        fallback,
        thresholding.min_jump,
        thresholding.min_gap_two_bubbles,
        thresholding.min_jump_surplus_for_global_fallback,
    )
    return FieldDecision(
        field.label,
        field.means,
        reading.attempted,
        reading.local_threshold,
        concatenate_marked_values(field.bubble_values, reading.attempted, empty_value),
        reading.multi_marked,
    )


def decide_sheet(
    fields: Sequence[FieldMeans],
    thresholding: SheetThresholding,
    empty_value: str,
) -> SheetDecisions:
    field_stds = [mean_value_std(field.means) for field in fields]
    all_means = [mean for field in fields for mean in field.means]
    file_level = file_thresholds(field_stds, all_means, thresholding)
    decided = [
        decide_field(
            field,
            file_level.outlier_deviation_threshold_for_file,
            file_level.file_level_fallback_threshold,
            thresholding,
            empty_value,
        )
        for field in fields
    ]
    return SheetDecisions(
        file_level.file_level_fallback_threshold,
        file_level.outlier_deviation_threshold_for_file,
        decided,
    )
