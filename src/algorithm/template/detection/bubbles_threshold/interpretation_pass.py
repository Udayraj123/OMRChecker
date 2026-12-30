# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure file-level thresholds: outlier deviation, fallback threshold and global max jump.

Port scope: plain values, lists and @dataclass results only, no drawing or OpenCV. The
pipeline class (objects.py) adds the debug plots around these same functions.
"""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003
from dataclasses import dataclass

from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    global_threshold,
)

FALLBACK_LOOSENESS = 4


# Literal defaults match the thresholding defaults in src/schemas/defaults/config.py
# (src/tests/port/test_sheet_decisions_defaults.py asserts they stay equal).
@dataclass(frozen=True)
class SheetThresholding:
    min_gap_two_bubbles: float = 30
    min_jump: float = 25
    min_jump_surplus_for_global_fallback: float = 5
    jump_delta: float = 30
    global_page_threshold: float = 200
    min_jump_std: float = 15
    jump_delta_std: float = 5
    global_page_threshold_std: float = 10


DEFAULT_SHEET_THRESHOLDING = SheetThresholding()


@dataclass(frozen=True)
class FileThresholds:
    outlier_deviation_threshold_for_file: float
    file_level_fallback_threshold: float
    global_max_jump: float


# Positional construction: python2ts maps keyword arguments to an object, not to parameters.
def sheet_thresholding_from(options: dict) -> SheetThresholding:
    defaults = DEFAULT_SHEET_THRESHOLDING
    return SheetThresholding(
        options.get("MIN_GAP_TWO_BUBBLES", defaults.min_gap_two_bubbles),
        options.get("MIN_JUMP", defaults.min_jump),
        options.get(
            "MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK",
            defaults.min_jump_surplus_for_global_fallback,
        ),
        options.get("JUMP_DELTA", defaults.jump_delta),
        options.get("GLOBAL_PAGE_THRESHOLD", defaults.global_page_threshold),
        options.get("MIN_JUMP_STD", defaults.min_jump_std),
        options.get("JUMP_DELTA_STD", defaults.jump_delta_std),
        options.get("GLOBAL_PAGE_THRESHOLD_STD", defaults.global_page_threshold_std),
    )


def outlier_deviation_threshold(
    field_stds: Sequence[float], thresholding: SheetThresholding
) -> float:
    return global_threshold(
        field_stds,
        thresholding.global_page_threshold_std,
        thresholding.min_jump_std,
        thresholding.jump_delta_std,
    ).threshold


def fallback_threshold(
    all_means: Sequence[float], thresholding: SheetThresholding
) -> float:
    return global_threshold(
        all_means,
        thresholding.global_page_threshold,
        thresholding.min_jump,
        thresholding.jump_delta,
        FALLBACK_LOOSENESS,
    ).threshold


def fallback_max_jump(
    all_means: Sequence[float], thresholding: SheetThresholding
) -> float:
    threshold_result = global_threshold(
        all_means,
        thresholding.global_page_threshold,
        thresholding.min_jump,
        thresholding.jump_delta,
        FALLBACK_LOOSENESS,
    )
    return threshold_result.high - threshold_result.low


def file_thresholds(
    field_stds: Sequence[float],
    all_means: Sequence[float],
    thresholding: SheetThresholding,
) -> FileThresholds:
    return FileThresholds(
        outlier_deviation_threshold(field_stds, thresholding),
        fallback_threshold(all_means, thresholding),
        fallback_max_jump(all_means, thresholding),
    )
