# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.bubbles_threshold.bubble_decisions import (
    concatenate_marked_values,
    decide_field_local_threshold,
    is_bubble_attempted,
    is_multi_marked,
    marked_bubble_values,
)
from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    local_threshold,
)

VALUES = ["A", "B", "C", "D"]
MEANS = [200.0, 198.0, 60.0, 201.0]


def test_field_local_threshold_uses_outlier_check_for_no_outliers() -> None:
    expected = local_threshold(MEANS, 150.0, True, 30.0, 10.0, 20.0)  # noqa: FBT003
    actual = decide_field_local_threshold(MEANS, 1.0, 2.0, 150.0, 30.0, 10.0, 20.0)
    assert actual == expected


def test_field_local_threshold_treats_high_std_as_outliers() -> None:
    expected = local_threshold(MEANS, 150.0, False, 30.0, 10.0, 20.0)  # noqa: FBT003
    actual = decide_field_local_threshold(MEANS, 5.0, 2.0, 150.0, 30.0, 10.0, 20.0)
    assert actual == expected


def test_attempted_when_mean_is_below_local_threshold() -> None:
    assert is_bubble_attempted(100.0, 40.0) is True
    assert is_bubble_attempted(100.0, 100.0) is False


def test_single_mark_concatenates_that_value() -> None:
    attempted = [False, False, True, False]
    assert marked_bubble_values(VALUES, attempted) == ["C"]
    assert concatenate_marked_values(VALUES, attempted, "") == "C"
    assert is_multi_marked(attempted) is False


def test_two_marks_are_multi_marked_and_concatenated_in_order() -> None:
    attempted = [True, False, True, False]
    assert concatenate_marked_values(VALUES, attempted, "") == "AC"
    assert is_multi_marked(attempted) is True


def test_no_mark_returns_the_empty_value() -> None:
    attempted = [False, False, False, False]
    assert concatenate_marked_values(VALUES, attempted, "-") == "-"
    assert is_multi_marked(attempted) is False
