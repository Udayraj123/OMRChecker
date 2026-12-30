# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bounded duration → intensity helpers for hybrid factory / pipeline hosts.

Maps wall or span ``duration_s`` into a clipped unit intensity so short field
leaves stay reactive while long preprocess/detect waves soft-cap (no runaway
belt speed or bay glow).
"""

from __future__ import annotations

import math
from typing import Final

DEFAULT_MIN_S: Final = 1e-5
DEFAULT_MAX_S: Final = 0.25
DEFAULT_GAMMA: Final = 0.55
DEFAULT_MIN_DWELL_S: Final = 0.05
DEFAULT_MAX_DWELL_S: Final = 1.2
DEFAULT_BELT_BASE: Final = 1.0
DEFAULT_BELT_BOOST: Final = 1.8


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    """Hermite soft clip: flat outside ``[edge0, edge1]``, cubic in between."""
    if edge1 <= edge0:
        return 0.0 if value < edge0 else 1.0
    t = clamp((value - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def duration_to_intensity(
    duration_s: float,
    *,
    min_s: float = DEFAULT_MIN_S,
    max_s: float = DEFAULT_MAX_S,
    gamma: float = DEFAULT_GAMMA,
) -> float:
    """Log-domain soft clip of seconds into ``[0, 1]``, then gamma for reactivity."""
    if duration_s <= 0.0 or max_s <= min_s:
        return 0.0
    log_min = math.log(min_s)
    log_max = math.log(max_s)
    log_fraction = (math.log(max(duration_s, min_s)) - log_min) / (log_max - log_min)
    clipped = smoothstep(0.0, 1.0, log_fraction)
    return clipped**gamma


def dwell_seconds_from_duration(duration_s: float) -> float:
    """Map span duration to a playhead dwell, clipped between min/max dwell."""
    intensity = duration_to_intensity(duration_s)
    return DEFAULT_MIN_DWELL_S + intensity * (DEFAULT_MAX_DWELL_S - DEFAULT_MIN_DWELL_S)


def belt_speed_scale(duration_s: float) -> float:
    """Faster belt when recent spans are short; slow when a long bay is active."""
    intensity = duration_to_intensity(duration_s)
    # Long → high intensity → slower belt (inverse).
    return DEFAULT_BELT_BASE + (1.0 - intensity) * DEFAULT_BELT_BOOST
