# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure corner geometry for sheet and marker quadrilaterals.

Port scope: plain numbers and dataclasses only, no NumPy, OpenCV or drawing.
Enforced by src/tests/architecture/port_conventions.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.algorithm.template.layout.layout_geometry import (
    CornerQuad,
    LayoutPoint,
)

MAX_CORNER_COSINE = 0.35


@dataclass(frozen=True)
class CornerIndices:
    """Positions in the input list of the (top-left, top-right, bottom-right, bottom-left) corners."""

    top_left: int
    top_right: int
    bottom_right: int
    bottom_left: int


def cosine_angle(
    first_end: LayoutPoint, second_end: LayoutPoint, vertex: LayoutPoint
) -> float:
    # Promote before multiplying: NumPy int32 corners overflow in the products.
    dx1 = float(first_end.x - vertex.x)
    dy1 = float(first_end.y - vertex.y)
    dx2 = float(second_end.x - vertex.x)
    dy2 = float(second_end.y - vertex.y)
    return (dx1 * dx2 + dy1 * dy2) / math.sqrt(
        (dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2) + 1e-10
    )


def is_rectangle(quad: CornerQuad) -> bool:
    max_cosine = max(
        abs(cosine_angle(quad.bottom_right, quad.top_left, quad.top_right)),
        abs(cosine_angle(quad.bottom_left, quad.top_right, quad.bottom_right)),
        abs(cosine_angle(quad.top_left, quad.bottom_right, quad.bottom_left)),
    )
    # Written as "not >=" so a NaN corner passes, as the original check did.
    return not max_cosine >= MAX_CORNER_COSINE


def first_minimum_index(values: list[float]) -> int:
    """Index of the smallest value, the first one on ties (-1 when empty)."""
    for index, value in enumerate(values):
        if value == min(values):
            return index
    return -1


def first_maximum_index(values: list[float]) -> int:
    """Index of the largest value, the first one on ties (-1 when empty)."""
    for index, value in enumerate(values):
        if value == max(values):
            return index
    return -1


def order_corner_indices(points: list[LayoutPoint]) -> CornerIndices:
    """Positions of (top-left, top-right, bottom-right, bottom-left), first index on ties."""
    sums = [point.x + point.y for point in points]
    diffs = [point.y - point.x for point in points]
    return CornerIndices(
        first_minimum_index(sums),
        first_minimum_index(diffs),
        first_maximum_index(sums),
        first_maximum_index(diffs),
    )


def pick_point(points: list[LayoutPoint], index: int) -> LayoutPoint:
    for position, point in enumerate(points):
        if position == index:
            return point
    return LayoutPoint(0.0, 0.0)


def order_corners(points: list[LayoutPoint]) -> CornerQuad:
    indices = order_corner_indices(points)
    return CornerQuad(
        pick_point(points, indices.top_left),
        pick_point(points, indices.top_right),
        pick_point(points, indices.bottom_right),
        pick_point(points, indices.bottom_left),
    )


def shift_corners(quad: CornerQuad, origin: LayoutPoint) -> CornerQuad:
    return CornerQuad(
        LayoutPoint(origin.x + quad.top_left.x, origin.y + quad.top_left.y),
        LayoutPoint(origin.x + quad.top_right.x, origin.y + quad.top_right.y),
        LayoutPoint(origin.x + quad.bottom_right.x, origin.y + quad.bottom_right.y),
        LayoutPoint(origin.x + quad.bottom_left.x, origin.y + quad.bottom_left.y),
    )


def corners_to_lists(quad: CornerQuad) -> list[list[float]]:
    return [
        [quad.top_left.x, quad.top_left.y],
        [quad.top_right.x, quad.top_right.y],
        [quad.bottom_right.x, quad.bottom_right.y],
        [quad.bottom_left.x, quad.bottom_left.y],
    ]


def compute_point_distance(point_1: LayoutPoint, point_2: LayoutPoint) -> float:
    # sqrt of a sum rounds the same in CPython and JavaScript; math.hypot does not.
    dx = float(point_1.x - point_2.x)
    dy = float(point_1.y - point_2.y)
    return math.sqrt(dx * dx + dy * dy)


def compute_warp_max_width(quad: CornerQuad) -> int:
    return max(
        int(compute_point_distance(quad.top_right, quad.top_left)),
        int(compute_point_distance(quad.bottom_right, quad.bottom_left)),
    )


def compute_warp_max_height(quad: CornerQuad) -> int:
    return max(
        int(compute_point_distance(quad.top_right, quad.bottom_right)),
        int(compute_point_distance(quad.top_left, quad.bottom_left)),
    )


def compute_warp_box_dimensions(quad: CornerQuad) -> LayoutPoint:
    """Width (x) and height (y) of the rectified page, from the ordered corners."""
    return LayoutPoint(compute_warp_max_width(quad), compute_warp_max_height(quad))


def compute_warp_destination_points(quad: CornerQuad) -> CornerQuad:
    max_width = compute_warp_max_width(quad)
    max_height = compute_warp_max_height(quad)
    return CornerQuad(
        LayoutPoint(0, 0),
        LayoutPoint(max_width - 1, 0),
        LayoutPoint(max_width - 1, max_height - 1),
        LayoutPoint(0, max_height - 1),
    )
