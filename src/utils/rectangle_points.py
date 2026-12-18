# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] and point helpers that MathUtils delegates to; port scope (module functions only).

Corners are ordered (top-left, top-right, bottom-right, bottom-left). Edge names are the
EdgeType values, which are the strings "TOP", "RIGHT", "BOTTOM" and "LEFT".
"""

from __future__ import annotations

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_scan_zone_corners,
)
from src.utils.corner_geometry import corners_to_lists


def add_points(
    new_origin: tuple[float, float], point: tuple[float, float]
) -> list[float]:
    origin_x, origin_y = new_origin
    point_x, point_y = point
    return [origin_x + point_x, origin_y + point_y]


def shift_points_from_origin(
    new_origin: tuple[float, float], list_of_points: list[tuple[float, float]]
) -> list[list[float]]:
    return [add_points(new_origin, point) for point in list_of_points]


def get_rectangle_points(x: float, y: float, w: float, h: float) -> list[list[float]]:
    # Zero margins and include_margins False: the zone's own corners.
    corners = compute_scan_zone_corners(
        LayoutPoint(x, y),
        w,
        h,
        0,
        0,
        0,
        0,
        False,  # noqa: FBT003 - positional for port
    )
    return corners_to_lists(corners)


def get_rectangle_points_from_box(
    origin: tuple[float, float], dimensions: tuple[float, float]
) -> list[list[float]]:
    x, y = origin
    w, h = dimensions
    return get_rectangle_points(x, y, w, h)


def select_edge_from_rectangle(
    rectangle: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ],
    edge_type: str,
) -> list[tuple[float, float]]:
    tl, tr, br, bl = rectangle
    if edge_type == "TOP":
        return [tl, tr]
    if edge_type == "RIGHT":
        return [tr, br]
    if edge_type == "BOTTOM":
        return [br, bl]
    if edge_type == "LEFT":
        return [bl, tl]
    return [tl, tr]
