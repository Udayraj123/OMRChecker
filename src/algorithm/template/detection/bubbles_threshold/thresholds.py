# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure threshold math for bubble interpretation.

Port scope: functions over plain float lists and @dataclass results only.
Enforced by src/tests/architecture/port_conventions.py.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence  # noqa: TC003
from dataclasses import dataclass


@dataclass(frozen=True)
class LocalThreshold:
    threshold: float
    max_jump: float


@dataclass(frozen=True)
class GlobalThreshold:
    threshold: float
    low: float
    high: float
    debug_threshold: float


@dataclass(frozen=True)
class GapJump:
    size: float
    base: float


def gap_midpoint(jump: GapJump) -> float:
    return jump.base + jump.size / 2


def _find_gap_jumps(ordered: Sequence[float], half_gap_window: int) -> list[GapJump]:
    # Pairs each value with the one 2*half_gap_window places ahead, using slices only.
    span = 2 * half_gap_window
    lows = ordered[: max(0, len(ordered) - span)]
    highs = ordered[span:]
    # lows and highs have equal length by construction.
    return [GapJump(high - low, low) for low, high in zip(lows, highs)]  # noqa: B905


def _largest_jump(jumps: Sequence[GapJump], min_jump: float) -> GapJump | None:
    above = [jump for jump in jumps if jump.size > min_jump]
    if len(above) == 0:
        return None
    return max(above, key=lambda jump: jump.size)


def _two_bubble_threshold(
    ordered: Sequence[float], fallback: float, min_jump: float, min_gap: float
) -> LocalThreshold:
    gap = max(ordered) - min(ordered)
    threshold = fallback if gap < min_gap else statistics.fmean(ordered)
    return LocalThreshold(threshold, min_jump)


def local_threshold(  # noqa: PLR0913
    means: Sequence[float],
    fallback: float,
    no_outliers: bool,  # noqa: FBT001
    min_jump: float,
    min_gap_two_bubbles: float,
    confident_jump_surplus: float,
) -> LocalThreshold:
    ordered = sorted(means, key=lambda mean: mean)
    if len(ordered) < 3:
        return _two_bubble_threshold(ordered, fallback, min_jump, min_gap_two_bubbles)

    best = _largest_jump(_find_gap_jumps(ordered, 1), min_jump)
    threshold = 255.0 if best is None else gap_midpoint(best)
    max_jump = min_jump if best is None else best.size
    if max_jump < min_jump + confident_jump_surplus and (
        no_outliers or threshold == 255
    ):
        return LocalThreshold(fallback, max_jump)
    return LocalThreshold(threshold, max_jump)


def global_threshold(
    means: Sequence[float],
    default_threshold: float,
    min_jump: float,
    jump_delta: float,
    gap_window_width: int = 1,
) -> GlobalThreshold:
    ordered = sorted(means, key=lambda mean: mean)
    half_gap_window = (gap_window_width + 1) // 2
    jumps = _find_gap_jumps(ordered, half_gap_window)

    best = _largest_jump(jumps, min_jump)
    threshold = default_threshold if best is None else gap_midpoint(best)
    max_jump = min_jump if best is None else best.size

    distant = [
        jump for jump in jumps if abs(threshold - gap_midpoint(jump)) > jump_delta
    ]
    debug_best = _largest_jump(distant, min_jump)
    debug_threshold = (
        default_threshold if debug_best is None else gap_midpoint(debug_best)
    )
    return GlobalThreshold(
        threshold,
        threshold - max_jump // 2,
        threshold + max_jump // 2,
        debug_threshold,
    )
