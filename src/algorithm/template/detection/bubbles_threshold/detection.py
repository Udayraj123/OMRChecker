# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure bubble read geometry. Port scope: plain integers and frozen dataclasses only, no OpenCV.

The OpenCV read itself stays in objects.py (BubblesFieldDetection).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BubbleRect:
    row_start: float
    row_end: float
    col_start: float
    col_end: float


# Positional construction: python2ts maps keyword arguments to an object, not to parameters.
def bubble_read_rect(
    box_width: float, box_height: float, x: float, y: float
) -> BubbleRect:
    return BubbleRect(y, y + box_height, x, x + box_width)
