# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.processors.marker_tuning import (
    DEFAULT_MARKER_TUNING,
    MarkerTuning,
    resolve_marker_tuning,
)


def test_empty_tuning_resolves_to_the_defaults() -> None:
    assert resolve_marker_tuning({}) == DEFAULT_MARKER_TUNING


def test_defaults_match_the_documented_values() -> None:
    assert MarkerTuning(0.3, 85, 115, 5, True) == DEFAULT_MARKER_TUNING  # noqa: FBT003


def test_user_values_override_each_default() -> None:
    resolved = resolve_marker_tuning(
        {
            "min_matching_threshold": 0.5,
            "marker_rescale_range": [80, 120],
            "marker_rescale_steps": 7,
            "apply_erode_subtract": False,
        }
    )
    assert resolved == MarkerTuning(0.5, 80, 120, 7, False)  # noqa: FBT003


def test_rescale_steps_are_an_integer() -> None:
    assert isinstance(
        resolve_marker_tuning({"marker_rescale_steps": 4.0}).rescale_steps, int
    )
