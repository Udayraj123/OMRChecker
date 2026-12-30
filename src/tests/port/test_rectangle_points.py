# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Rectangle helpers of MathUtils, recorded from the class before it moved to rectangle_points."""

from __future__ import annotations

from src.utils import rectangle_points
from src.utils.math import MathUtils

RECTANGLE = [[3, 5], [43, 5], [43, 25], [3, 25]]
# The port contract takes tuples; MathUtils callers pass lists, which behave the same at runtime.
RECTANGLE_TUPLES = ((3, 5), (43, 5), (43, 25), (3, 25))


def test_rectangle_corners_are_recorded_in_tl_tr_br_bl_order() -> None:
    assert rectangle_points.get_rectangle_points(3, 5, 40, 20) == RECTANGLE
    assert rectangle_points.get_rectangle_points(-2.5, 0, 7, 9.5) == [
        [-2.5, 0],
        [4.5, 0],
        [4.5, 9.5],
        [-2.5, 9.5],
    ]


def test_box_form_matches_the_plain_form() -> None:
    assert rectangle_points.get_rectangle_points_from_box((3, 5), (40, 20)) == RECTANGLE


def test_shift_and_add_move_points_by_the_origin() -> None:
    assert rectangle_points.shift_points_from_origin((10, 7), [(1, 2), (3, 4)]) == [
        [11, 9],
        [13, 11],
    ]
    assert rectangle_points.add_points((1, 2), (3.5, 4)) == [4.5, 6]


def test_edges_pick_their_two_corners_and_unknown_edges_fall_back_to_top() -> None:
    assert rectangle_points.select_edge_from_rectangle(RECTANGLE_TUPLES, "TOP") == [
        (3, 5),
        (43, 5),
    ]
    assert rectangle_points.select_edge_from_rectangle(RECTANGLE_TUPLES, "RIGHT") == [
        (43, 5),
        (43, 25),
    ]
    assert rectangle_points.select_edge_from_rectangle(RECTANGLE_TUPLES, "BOTTOM") == [
        (43, 25),
        (3, 25),
    ]
    assert rectangle_points.select_edge_from_rectangle(RECTANGLE_TUPLES, "LEFT") == [
        (3, 25),
        (3, 5),
    ]
    assert rectangle_points.select_edge_from_rectangle(RECTANGLE_TUPLES, "X") == [
        (3, 5),
        (43, 5),
    ]


def test_mathutils_still_delegates_to_the_same_results() -> None:
    assert MathUtils.get_rectangle_points(3, 5, 40, 20) == RECTANGLE
    assert MathUtils.shift_points_from_origin([10, 7], [[1, 2]]) == [[11, 9]]
    assert MathUtils.select_edge_from_rectangle(RECTANGLE, "LEFT") == [
        [3, 25],
        [3, 5],
    ]
