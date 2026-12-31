# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The pure corner geometry matches the original NumPy formulas exactly."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence  # noqa: TC003
from typing import Any

import numpy as np
import pytest

from src.algorithm.template.layout.layout_geometry import CornerQuad, LayoutPoint
from src.utils.corner_adapters import corners_from_lists
from src.utils.corner_geometry import (
    cosine_angle,
    is_rectangle,
    order_corner_indices,
)
from src.utils.math import MathUtils


def _point(values: Sequence[float]) -> LayoutPoint:
    return LayoutPoint(values[0], values[1])


def _reference_angle(p_1, p_2, p_0) -> float:
    # The formula the removed MathUtils.angle wrapper used before the pure module existed.
    dx1 = float(p_1[0] - p_0[0])
    dy1 = float(p_1[1] - p_0[1])
    dx2 = float(p_2[0] - p_0[0])
    dy2 = float(p_2[1] - p_0[1])
    return (dx1 * dx2 + dy1 * dy2) / np.sqrt(
        (dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2) + 1e-10
    )


def _reference_is_rectangle(approx) -> bool:
    max_cosine = 0
    for i in range(2, 5):
        cosine = abs(_reference_angle(approx[i % 4], approx[i - 2], approx[i - 1]))
        max_cosine = max(cosine, max_cosine)
    return not max_cosine >= MathUtils.MAX_COSINE


def _reference_order(points) -> list[int]:
    points = np.array(points, dtype="int")
    sum_of_points = points.sum(axis=1)
    diff = np.diff(points, axis=1)
    return [
        int(np.argmin(sum_of_points)),
        int(np.argmin(diff)),
        int(np.argmax(sum_of_points)),
        int(np.argmax(diff)),
    ]


def _quad(*points: tuple[float, float]) -> CornerQuad:
    return corners_from_lists([list(point) for point in points])


def _indices(points: list[tuple[int, int]]) -> list[int]:
    found = order_corner_indices([_point(point) for point in points])
    return [found.top_left, found.top_right, found.bottom_right, found.bottom_left]


def _random_quads(count: int) -> list[list[tuple[int, int]]]:
    rng = random.Random(20261203)  # noqa: S311 - test data, not security
    return [
        [(rng.randint(0, 2000), rng.randint(0, 2000)) for _ in range(4)]
        for _ in range(count)
    ]


def test_cosine_angle_matches_the_numpy_formula_exactly() -> None:
    for quad in _random_quads(500):
        p_1, p_2, p_0 = quad[0], quad[1], quad[2]
        assert cosine_angle(_point(p_1), _point(p_2), _point(p_0)) == _reference_angle(
            p_1, p_2, p_0
        )


def test_is_rectangle_matches_the_original_decision() -> None:
    for quad in _random_quads(500):
        assert is_rectangle(_quad(*quad)) == _reference_is_rectangle(np.array(quad))


def test_is_rectangle_accepts_an_axis_aligned_box_and_rejects_a_skewed_quad() -> None:
    assert is_rectangle(_quad((0, 0), (10, 0), (10, 6), (0, 6)))
    assert not is_rectangle(_quad((0, 0), (10, 0), (14, 6), (0, 6)))


def test_is_rectangle_needs_exactly_four_corners() -> None:
    with pytest.raises(ValueError, match="expected 4"):
        corners_from_lists([[0, 0], [10, 0], [10, 6]])


def test_nan_corner_still_passes_as_the_original_check_did() -> None:
    assert is_rectangle(_quad((0, 0), (math.nan, 0), (10, 6), (0, 6)))


def test_order_corner_indices_matches_the_numpy_ordering() -> None:
    for quad in _random_quads(500):
        assert _indices(quad) == _reference_order(quad)


def test_order_corner_indices_takes_the_first_index_on_ties() -> None:
    # Sums tie at 2 (indices 0-2) and diffs tie at 0 (indices 0 and 3).
    tied = [(1, 1), (0, 2), (2, 0), (3, 3)]
    assert _indices(tied) == [0, 2, 3, 1]
    assert _reference_order(tied) == [0, 2, 3, 1]


def test_order_four_points_routes_through_the_pure_ordering() -> None:
    rect, indices = MathUtils.order_four_points([(5, 5), (0, 0), (5, 0), (0, 5)])
    assert indices == [1, 2, 0, 3]
    assert rect.tolist() == [[0, 0], [5, 0], [5, 5], [0, 5]]


def test_cosine_angle_does_not_overflow_on_numpy_int32_corners() -> None:
    # Products of 32-bit differences overflow past 2**31; the sheet corners hit this range.
    # Typed as Any: the point is the NumPy dtype, which the pure signature does not show.
    p_1: Any = np.array([3000, 0], dtype=np.int32)
    p_2: Any = np.array([0, 3000], dtype=np.int32)
    p_0: Any = np.array([0, 0], dtype=np.int32)
    assert cosine_angle(_point(p_1), _point(p_2), _point(p_0)) == _reference_angle(
        p_1, p_2, p_0
    )
    corners: Any = [
        np.array([0, 0], dtype=np.int32),
        np.array([30000, 0], dtype=np.int32),
        np.array([30000, 20000], dtype=np.int32),
        np.array([0, 20000], dtype=np.int32),
    ]
    assert is_rectangle(corners_from_lists(corners))
