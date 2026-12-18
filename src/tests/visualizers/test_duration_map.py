# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.visualizers.duration_map import (
    belt_speed_scale,
    duration_to_intensity,
    dwell_seconds_from_duration,
    smoothstep,
)


def test_smoothstep_clips_outside_edges() -> None:
    assert smoothstep(0.0, 1.0, -1.0) == 0.0
    assert smoothstep(0.0, 1.0, 2.0) == 1.0
    mid = smoothstep(0.0, 1.0, 0.5)
    assert 0.4 < mid < 0.6


def test_duration_intensity_is_bounded_and_monotone() -> None:
    assert duration_to_intensity(0.0) == 0.0
    low = duration_to_intensity(1e-5)
    mid = duration_to_intensity(0.01)
    high = duration_to_intensity(0.25)
    huge = duration_to_intensity(10.0)
    assert 0.0 <= low <= mid <= high <= 1.0
    assert huge == high


def test_dwell_and_belt_react_within_clips() -> None:
    short_dwell = dwell_seconds_from_duration(1e-5)
    long_dwell = dwell_seconds_from_duration(0.25)
    assert 0.05 <= short_dwell <= long_dwell <= 1.2
    assert belt_speed_scale(1e-5) > belt_speed_scale(0.25)
