# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure tuning resolution for CropOnMarkers. The defaults here are the only copy; production and
# the TypeScript port both read them (see AGENTS.md, Python to TypeScript porting).
from dataclasses import dataclass


@dataclass(frozen=True)
class MarkerTuning:
    min_matching_threshold: float
    rescale_low: float
    rescale_high: float
    rescale_steps: int
    apply_erode_subtract: bool


DEFAULT_MARKER_TUNING = MarkerTuning(0.3, 85, 115, 5, True)  # noqa: FBT003


# Positional construction: python2ts maps keyword arguments to an object, not to the
# generated constructor's parameters.
def resolve_marker_tuning(tuning: dict) -> MarkerTuning:
    rescale_low, rescale_high = tuning.get(
        "marker_rescale_range",
        [DEFAULT_MARKER_TUNING.rescale_low, DEFAULT_MARKER_TUNING.rescale_high],
    )
    return MarkerTuning(
        tuning.get(
            "min_matching_threshold", DEFAULT_MARKER_TUNING.min_matching_threshold
        ),
        rescale_low,
        rescale_high,
        int(tuning.get("marker_rescale_steps", DEFAULT_MARKER_TUNING.rescale_steps)),
        tuning.get("apply_erode_subtract", DEFAULT_MARKER_TUNING.apply_erode_subtract),
    )
