# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Parity of the pure zone and marker geometry with the NumPy and dict formulas they replaced."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    QuadrantBounds,
    QuadrantMargins,
    compute_center_point,
    compute_marker_scales,
    compute_quadrant_bounds,
    compute_quadrant_margins,
    compute_quadrant_origin,
    compute_scan_zone_corners,
)
from src.utils.corner_adapters import corners_from_lists
from src.utils.corner_geometry import (
    compute_warp_box_dimensions,
    compute_warp_destination_points,
    corners_to_lists,
)


def _reference_marker_scales(lo: float, hi: float, steps: int) -> list[float]:
    descent = (hi - lo) // steps
    return [
        float(r0 * 1 / 100) for r0 in np.arange(hi, lo, -1 * descent) if r0 / 100 > 0
    ]


@pytest.mark.parametrize(
    ("lo", "hi", "steps"),
    [
        (85, 115, 5),
        (80, 120, 4),
        (90, 110, 7),
        (50, 150, 3),
        (85.0, 115.0, 5),
        (84.5, 115.5, 6),
    ],
)
def test_marker_scales_match_numpy_arange_exactly(
    lo: float, hi: float, steps: int
) -> None:
    assert compute_marker_scales(lo, hi, steps) == _reference_marker_scales(
        lo, hi, steps
    )


def test_marker_scales_start_at_the_top_of_the_range() -> None:
    scales = compute_marker_scales(85, 115, 5)
    assert scales[0] == 1.15
    assert all(scale > 0 for scale in scales)


def test_quadrant_origin_and_margins_match_the_dict_formula() -> None:
    # Sample 1 shapes: 650x900 image, 40x40 marker.
    bounds = compute_quadrant_bounds("topLeftMarker", 650, 900)
    assert bounds == QuadrantBounds(LayoutPoint(1, 1), LayoutPoint(450, 325))
    origin = compute_quadrant_origin(bounds, 40, 40)
    margins = compute_quadrant_margins(bounds, 40, 40)
    assert origin == LayoutPoint((1 + 450 - 40) // 2, (1 + 325 - 40) // 2)
    assert margins == QuadrantMargins((449 - 40) / 2 - 1, (324 - 40) / 2 - 1)


def test_quadrant_bounds_reject_an_unknown_quadrant() -> None:
    with pytest.raises(ValueError, match="Unexpected quadrant patch_type"):
        compute_quadrant_bounds("middle", 650, 900)


def test_scan_zone_corners_with_and_without_margins() -> None:
    origin = LayoutPoint(10, 20)
    corners = compute_scan_zone_corners(origin, 30, 40, 1, 2, 3, 4, False)  # noqa: FBT003
    assert corners_to_lists(corners) == [[10, 20], [40, 20], [40, 60], [10, 60]]
    # margins are (left, right, top, bottom)
    with_margins = compute_scan_zone_corners(origin, 30, 40, 1, 2, 3, 4, True)  # noqa: FBT003
    assert corners_to_lists(with_margins) == [[9, 17], [42, 17], [42, 64], [9, 64]]


def test_center_point_is_the_integer_midpoint_of_top_left_and_bottom_right() -> None:
    assert compute_center_point(
        LayoutPoint(10, 20), LayoutPoint(50, 31)
    ) == LayoutPoint(30, 25)
    assert compute_center_point(LayoutPoint(-7, 0), LayoutPoint(4, 3)) == LayoutPoint(
        (-7 + 4) // 2, 3 // 2
    )


def _reference_warp_destinations(
    ordered: list[list[float]],
) -> tuple[list[list[int]], tuple[int, int]]:
    (tl, tr, br, bl) = ordered

    def distance(a: list[float], b: list[float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    max_width = max(int(distance(tr, tl)), int(distance(br, bl)))
    max_height = max(int(distance(tr, br)), int(distance(tl, bl)))
    points = [
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1],
    ]
    return points, (max_width, max_height)


def test_warp_destinations_and_dimensions_match_the_reference() -> None:
    ordered = [[0.2, 0.7], [99.9, 1.3], [101.4, 77.8], [0.5, 80.2]]
    points, dims = _reference_warp_destinations(ordered)
    quad = corners_from_lists(ordered)
    assert corners_to_lists(compute_warp_destination_points(quad)) == points
    assert compute_warp_box_dimensions(quad) == LayoutPoint(dims[0], dims[1])
