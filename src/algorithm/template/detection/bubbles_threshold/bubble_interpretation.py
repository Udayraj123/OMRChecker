# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure per-bubble verdict. Port scope: plain values and a frozen dataclass only."""

from dataclasses import dataclass

from src.algorithm.template.detection.bubbles_threshold.bubble_decisions import (
    is_bubble_attempted,
)


@dataclass(frozen=True)
class BubbleVerdict:
    mean_value: float
    local_threshold: float
    is_attempted: bool


def classify_bubble(mean_value: float, local_threshold: float) -> BubbleVerdict:
    attempted = is_bubble_attempted(local_threshold, mean_value)
    return BubbleVerdict(mean_value, local_threshold, attempted)
