# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure arc-length mapping of a contour onto a straight line.

Port scope: plain numbers and dataclasses only, no NumPy, OpenCV or drawing.
Enforced by src/tests/architecture/port_conventions.py.
"""

from __future__ import annotations

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.utils.corner_geometry import compute_point_distance

ALLOWED_END_ERROR_RATIO = 0.02
MIN_CONTROL_POINTS = 2


def point_on_line_by_ratio(
    line_start: LayoutPoint, line_end: LayoutPoint, length_ratio: float
) -> LayoutPoint:
    return LayoutPoint(
        line_start.x + (line_end.x - line_start.x) * length_ratio,
        line_start.y + (line_end.y - line_start.y) * length_ratio,
    )


def cumulative_arc_lengths(source: list[LayoutPoint]) -> list[float]:
    """Arc length from the first point to each point, starting with 0.0."""
    # zip stays because python2ts has no pairwise; the lint rule is silenced here.
    lengths = [0.0]
    running = 0.0
    for previous, current in zip(source[:-1], source[1:]):  # noqa: B905, RUF007
        running += compute_point_distance(current, previous)
        lengths.append(running)
    return lengths


def arc_length_destinations(
    source: list[LayoutPoint],
    line_start: LayoutPoint,
    line_end: LayoutPoint,
    max_points: int,
) -> list[LayoutPoint]:
    """Spread each source point onto the line by its cumulative arc-length ratio."""
    if len(source) == 0:
        empty_message = "empty contour"
        raise ValueError(empty_message)
    lengths = cumulative_arc_lengths(source)
    # Cumulative lengths never decrease, so the largest one is the contour length.
    contour_length = max(lengths)
    if contour_length == 0.0 and len(lengths) > 1:
        zero_message = "zero-length contour cannot be mapped onto a line"
        raise ValueError(zero_message)
    # A zero arc length maps to the line start exactly, so the first point needs no special case.
    warped_points = [
        point_on_line_by_ratio(line_start, line_end, arc / contour_length)
        for arc in lengths
    ]

    if len(warped_points) > max_points:
        too_many_message = (
            f"len(warped_points)={len(warped_points)} > max_points={max_points}"
        )
        raise RuntimeError(too_many_message)

    # The last ratio is exactly 1.0, so it lands on the line start plus its full length.
    last_point = (
        point_on_line_by_ratio(line_start, line_end, 1.0)
        if len(lengths) > 1
        else line_start
    )
    line_length = compute_point_distance(line_start, line_end)
    if line_length == 0.0:
        zero_line_message = "zero-length line cannot hold the contour"
        raise ValueError(zero_line_message)
    if compute_point_distance(last_point, line_end) / line_length > (
        ALLOWED_END_ERROR_RATIO
    ):
        unreached_message = "the warped contour does not reach the line end"
        raise RuntimeError(unreached_message)
    return warped_points


def destinations_for_contour(
    source: list[LayoutPoint],
    line_start: LayoutPoint,
    line_end: LayoutPoint,
    max_points: int,
) -> list[LayoutPoint]:
    """Destinations for the contour rows, refusing a point budget below the minimum."""
    if max_points < MIN_CONTROL_POINTS:
        too_few_message = f"max_points={max_points} < {MIN_CONTROL_POINTS}"
        raise ValueError(too_few_message)
    return arc_length_destinations(source, line_start, line_end, max_points)
