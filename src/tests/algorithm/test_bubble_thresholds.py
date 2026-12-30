# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    global_threshold,
    local_threshold,
)


def test_local_two_bubbles_close_uses_fallback() -> None:
    result = local_threshold(
        [100.0, 110.0],
        fallback=180.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == 180.0
    assert result.max_jump == 25


def test_local_two_bubbles_far_apart_uses_mean() -> None:
    result = local_threshold(
        [100.0, 200.0],
        fallback=180.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == pytest.approx(150.0)


def test_local_finds_midpoint_of_largest_jump() -> None:
    # sorted: 10, 11, 12, 199, 200, 201 -> largest jump 188 between 11 and 199
    result = local_threshold(
        [200.0, 10.0, 12.0, 199.0, 11.0, 201.0],
        fallback=0.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == pytest.approx(11.0 + 188.0 / 2)
    assert result.max_jump == pytest.approx(188.0)


def test_local_is_independent_of_input_order() -> None:
    values = [10.0, 11.0, 12.0, 199.0, 200.0, 201.0]
    forward = local_threshold(
        values,
        0.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    reversed_order = local_threshold(
        list(reversed(values)),
        0.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert forward == reversed_order


def test_local_without_confident_jump_falls_back_when_all_same() -> None:
    result = local_threshold(
        [50.0, 52.0, 51.0],
        fallback=120.0,
        no_outliers=True,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == 120.0


def test_local_small_jump_kept_when_outliers_allowed() -> None:
    # sorted: 10, 11, 37, 38 -> jump 27 is above min_jump but below the confident 30
    result = local_threshold(
        [10.0, 11.0, 37.0, 38.0],
        fallback=120.0,
        no_outliers=False,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == pytest.approx(10.0 + 27.0 / 2)
    assert result.max_jump == pytest.approx(27.0)


def test_local_small_jump_falls_back_when_no_outliers() -> None:
    result = local_threshold(
        [10.0, 11.0, 37.0, 38.0],
        fallback=120.0,
        no_outliers=True,
        min_jump=25,
        min_gap_two_bubbles=30,
        confident_jump_surplus=5,
    )
    assert result.threshold == 120.0


def test_global_returns_largest_gap_midpoint_and_band() -> None:
    # sorted: 10, 12, 14, 150, 152, 154 -> largest jump 138 between 12 and 150
    result = global_threshold(
        [10.0, 12.0, 14.0, 150.0, 152.0, 154.0],
        default_threshold=200.0,
        min_jump=25,
        jump_delta=30,
        gap_window_width=1,
    )
    assert result.threshold == pytest.approx(12.0 + 138.0 / 2)
    half = 138.0 // 2
    assert result.low == pytest.approx(result.threshold - half)
    assert result.high == pytest.approx(result.threshold + half)


def test_global_without_gap_uses_default() -> None:
    result = global_threshold(
        [10.0, 11.0, 12.0],
        default_threshold=200.0,
        min_jump=25,
        jump_delta=30,
        gap_window_width=1,
    )
    assert result.threshold == 200.0


def test_global_debug_threshold_needs_gap_outside_jump_delta() -> None:
    # the only jumps >25 both sit at the main threshold (81), so no second gap qualifies
    result = global_threshold(
        [10.0, 12.0, 14.0, 150.0, 152.0, 154.0],
        default_threshold=200.0,
        min_jump=25,
        jump_delta=30,
        gap_window_width=1,
    )
    assert result.debug_threshold == 200.0


def test_global_is_independent_of_input_order() -> None:
    values = [10.0, 12.0, 14.0, 150.0, 152.0, 154.0]
    forward = global_threshold(
        values, 200.0, min_jump=25, jump_delta=30, gap_window_width=1
    )
    reversed_order = global_threshold(
        list(reversed(values)), 200.0, min_jump=25, jump_delta=30, gap_window_width=1
    )
    assert forward == reversed_order
