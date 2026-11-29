# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure contrast parameters from a histogram. Histogram counts are non-negative, so the cumulative
# accumulator never decreases: each cut point is a count of entries below a threshold.
from dataclasses import dataclass


@dataclass(frozen=True)
class ContrastStretch:
    alpha: float
    beta: float
    is_identity: bool


def auto_contrast_stretch(
    histogram: list[float], clip_hist_percent: float
) -> ContrastStretch:
    hist_size = len(histogram)
    accumulator: list[float] = []
    running = 0.0
    for count in histogram:
        running = running + float(count)
        accumulator.append(running)
    maximum = sum([float(count) for count in histogram])

    clip_hist_percent = clip_hist_percent * (maximum / 100.0)
    clip_hist_percent = clip_hist_percent / 2.0
    top_threshold = maximum - clip_hist_percent

    entries_below_clip = len(
        [value for value in accumulator if value < clip_hist_percent]
    )
    entries_below_top = len([value for value in accumulator if value < top_threshold])

    minimum_gray = min(entries_below_clip, hist_size - 1)
    maximum_gray = max(entries_below_top - 1, 0)

    if maximum_gray <= minimum_gray:
        return ContrastStretch(1.0, 0.0, True)  # noqa: FBT003 - positional for the generator
    alpha = 255 / (maximum_gray - minimum_gray)
    beta = (0 - minimum_gray) * alpha
    return ContrastStretch(alpha, beta, False)  # noqa: FBT003 - positional for the generator
