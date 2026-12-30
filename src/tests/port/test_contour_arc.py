# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The arc-length destination points match the original ImageUtils formula exactly."""

from __future__ import annotations

import random

import numpy as np
import pytest

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.utils.contour_arc import arc_length_destinations, destinations_for_contour
from src.utils.image import ImageUtils
from src.utils.math import MathUtils

CASE_COUNT = 300


def _reference(source_contour, warped_line, max_points=None) -> tuple[list, list]:
    # The loop as it stood in ImageUtils before the pure module existed.
    total_points = len(source_contour)
    if max_points is None:
        max_points = total_points
    if max_points < 2:
        msg = f"max_points={max_points} < 2"
        raise ValueError(msg)
    start, end = warped_line
    warped_line_length = MathUtils.distance(start, end)
    contour_length = 0
    for i in range(1, total_points):
        contour_length += MathUtils.distance(source_contour[i], source_contour[i - 1])
    control_points, warped_points = [source_contour[0]], [start]
    current_arc_length = 0
    for i in range(1, total_points):
        boundary_point, previous_point = source_contour[i], source_contour[i - 1]
        current_arc_length += MathUtils.distance(boundary_point, previous_point)
        warped_point = MathUtils.get_point_on_line_by_ratio(
            warped_line, current_arc_length / contour_length
        )
        control_points.append(boundary_point)
        warped_points.append(warped_point)
    if len(warped_points) > max_points:
        msg = f"len(warped_points)={len(warped_points)} > max_points={max_points}"
        raise RuntimeError(msg)
    assert MathUtils.distance(warped_points[-1], end) / warped_line_length <= 0.02
    return control_points, warped_points


def _random_case(rng: random.Random) -> tuple[np.ndarray, tuple[list[int], list[int]]]:
    count = rng.randint(2, 40)
    contour = np.array(
        [(rng.randint(0, 900), rng.randint(0, 900)) for _ in range(count)],
        dtype=np.int32,
    )
    start = [rng.randint(0, 900), rng.randint(0, 900)]
    end = [rng.randint(0, 900), rng.randint(0, 900)]
    return contour, (start, end)


def test_wrapper_matches_original_formula_on_random_contours() -> None:
    rng = random.Random(20261207)  # noqa: S311 - reproducible test data
    for _ in range(CASE_COUNT):
        contour, line = _random_case(rng)
        if MathUtils.distance(*line) == 0 or not np.any(np.diff(contour, axis=0)):
            continue
        expected_controls, expected_warped = _reference(contour, line)
        controls, warped = ImageUtils.get_control_destination_points_from_contour(
            contour, line
        )
        assert [list(map(float, p)) for p in controls] == [
            list(map(float, p)) for p in expected_controls
        ]
        assert warped == expected_warped


def test_wrapper_honours_max_points_by_refusing_too_many_points() -> None:
    contour = np.array([(0, 0), (10, 0), (20, 0), (30, 0)], dtype=np.int32)
    with pytest.raises(RuntimeError, match=r"len\(warped_points\)=4 > max_points=3"):
        ImageUtils.get_control_destination_points_from_contour(
            contour, ([0, 0], [30, 0]), 3
        )


def test_refuses_max_points_below_two() -> None:
    contour = np.array([(0, 0), (10, 0)], dtype=np.int32)
    with pytest.raises(ValueError, match=r"max_points=1 < 2"):
        ImageUtils.get_control_destination_points_from_contour(
            contour, ([0, 0], [10, 0]), 1
        )


def test_refuses_an_empty_contour() -> None:
    with pytest.raises(ValueError, match="empty contour"):
        arc_length_destinations([], LayoutPoint(0, 0), LayoutPoint(1, 0), 2)


def test_pure_destinations_end_on_the_line_end() -> None:
    source = [LayoutPoint(0, 0), LayoutPoint(3, 4), LayoutPoint(3, 10)]
    warped = arc_length_destinations(source, LayoutPoint(0, 5), LayoutPoint(100, 5), 3)
    assert warped[0] == LayoutPoint(0, 5)
    assert warped[-1] == LayoutPoint(100.0, 5.0)
    assert len(warped) == len(source)


def test_refuses_a_zero_length_contour() -> None:
    source = [LayoutPoint(4, 4), LayoutPoint(4, 4)]
    with pytest.raises(ValueError, match="zero-length contour"):
        arc_length_destinations(source, LayoutPoint(0, 5), LayoutPoint(100, 5), 2)


def test_refuses_a_zero_length_line() -> None:
    source = [LayoutPoint(0, 0), LayoutPoint(3, 4)]
    with pytest.raises(ValueError, match="zero-length line"):
        arc_length_destinations(source, LayoutPoint(7, 5), LayoutPoint(7, 5), 2)


def test_destinations_spread_every_contour_row_across_the_line() -> None:
    source = [LayoutPoint(0, 0), LayoutPoint(10, 0), LayoutPoint(20, 0)]
    warped = destinations_for_contour(
        source, LayoutPoint(0, 0), LayoutPoint(40, 0), len(source)
    )
    assert [(p.x, p.y) for p in warped] == [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)]


def test_destinations_refuse_max_points_below_two() -> None:
    source = [LayoutPoint(0, 0), LayoutPoint(10, 0)]
    with pytest.raises(ValueError, match=r"max_points=1 < 2"):
        destinations_for_contour(source, LayoutPoint(0, 0), LayoutPoint(10, 0), 1)


def test_wrapper_routes_through_destinations_for_contour() -> None:
    rng = random.Random(20261208)  # noqa: S311 - reproducible test data
    for _ in range(CASE_COUNT):
        contour, line = _random_case(rng)
        if MathUtils.distance(*line) == 0 or not np.any(np.diff(contour, axis=0)):
            continue
        _controls, warped = ImageUtils.get_control_destination_points_from_contour(
            contour, line
        )
        source = [LayoutPoint(float(p[0]), float(p[1])) for p in contour]
        ported = destinations_for_contour(
            source,
            LayoutPoint(float(line[0][0]), float(line[0][1])),
            LayoutPoint(float(line[1][0]), float(line[1][1])),
            len(source),
        )
        assert warped == [[p.x, p.y] for p in ported]
