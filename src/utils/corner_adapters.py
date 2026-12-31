# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""NumPy and list adapters for the pure corner geometry (not port scope: they index lists)."""

from typing import TYPE_CHECKING

from src.algorithm.template.layout.layout_geometry import CornerQuad, LayoutPoint

if TYPE_CHECKING:
    from collections.abc import Sequence


def corners_from_lists(points: Sequence[Sequence[float]]) -> CornerQuad:
    """Adapter for NumPy or list callers: four [x, y] pairs in corner order."""
    first, second, third, fourth = points
    return CornerQuad(
        LayoutPoint(float(first[0]), float(first[1])),
        LayoutPoint(float(second[0]), float(second[1])),
        LayoutPoint(float(third[0]), float(third[1])),
        LayoutPoint(float(fourth[0]), float(fourth[1])),
    )
