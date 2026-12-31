# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""A field with no separable bubbles is judged by how clearly it reads, not by a gap."""

from __future__ import annotations

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    bubble_field_confidence_score,
)

WHITE_NOISY = [214.0, 215.2, 213.1, 216.0]


def test_empty_white_field_is_confident() -> None:
    assert bubble_field_confidence_score(WHITE_NOISY) >= 0.9


def test_uniform_dark_field_is_confident() -> None:
    assert bubble_field_confidence_score([40.0, 41.5, 39.0, 42.0]) >= 0.9


def test_uniform_mid_grey_field_is_not_confident() -> None:
    assert bubble_field_confidence_score([128.0, 129.0, 127.5, 128.5]) < 0.2


def test_lighter_grey_sits_between_white_and_mid_grey() -> None:
    grey = bubble_field_confidence_score([185.0, 186.0, 184.5, 185.5])
    assert 0.5 < grey < 0.9


def test_separated_field_keeps_gap_based_score() -> None:
    assert bubble_field_confidence_score([60.0, 215.0, 216.0, 214.0]) == 1.0
