# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Confusion zone: bubbles whose mean lies within the margin of the decision threshold."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    FILL_GRAYNESS_CUTOFF,
    FILL_GRAYNESS_REACH_MARGINS,
    ThresholdingConfidenceParams,
    bubble_confusion,
    fill_grayness,
)

FIXTURES = (
    Path(__file__).resolve().parents[3] / "docs/v2/factory3d-app/src/fixtures/confusion"
)


def _params(margin: float) -> ThresholdingConfidenceParams:
    return ThresholdingConfidenceParams(
        min_jump=25.0, confident_surplus=25.0, global_threshold_margin=margin
    )


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.stem)
def test_fixture_confusion_matches_expected(path: Path) -> None:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    params = _params(fixture["global_threshold_margin"])
    actual = [
        bubble_confusion(mean, fixture["decision_threshold"], params).in_confusion_zone
        for mean in fixture["means"]
    ]
    assert actual == fixture["expected_in_confusion_zone"]


def test_fixtures_cover_none_one_and_all_confused() -> None:
    counts = {
        sum(json.loads(path.read_text(encoding="utf-8"))["expected_in_confusion_zone"])
        for path in FIXTURES.glob("*.json")
    }
    assert {0, 1, 4} <= counts


def test_side_and_clarity_follow_decision_threshold() -> None:
    marked = bubble_confusion(100.0, 150.0, _params(10.0))
    assert (marked.mark_state, marked.threshold_clarity, marked.in_confusion_zone) == (
        "marked",
        1.0,
        False,
    )
    edge = bubble_confusion(155.0, 150.0, _params(10.0))
    assert (edge.mark_state, edge.threshold_clarity, edge.in_confusion_zone) == (
        "unmarked",
        0.5,
        True,
    )


def test_band_edge_is_not_confused() -> None:
    assert not bubble_confusion(160.0, 150.0, _params(10.0)).in_confusion_zone


def test_fill_grayness_peaks_at_half_fill_and_vanishes_at_the_extremes() -> None:
    assert fill_grayness(127.5) == 1.0
    assert fill_grayness(0.0) == 0.0
    assert fill_grayness(255.0) == 0.0
    assert fill_grayness(100.0) == fill_grayness(155.0)


def test_gray_bubble_just_outside_the_band_is_confused() -> None:
    gray = bubble_confusion(128.0, 150.0, _params(10.0))
    assert gray.in_confusion_zone is True
    assert gray.fill_grayness == fill_grayness(128.0)


def test_gray_bubble_far_from_the_threshold_is_not_confused() -> None:
    reach = FILL_GRAYNESS_REACH_MARGINS * 10.0
    far = bubble_confusion(150.0 - reach - 1.0, 150.0, _params(10.0))
    assert fill_grayness(150.0 - reach - 1.0) >= FILL_GRAYNESS_CUTOFF
    assert far.in_confusion_zone is False


def test_reach_edge_is_not_confused() -> None:
    reach = FILL_GRAYNESS_REACH_MARGINS * 10.0
    edge = bubble_confusion(150.0 - reach, 150.0, _params(10.0))
    assert edge.in_confusion_zone is False
