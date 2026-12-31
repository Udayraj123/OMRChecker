# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Image operations of ImageUtils that the TypeScript port runs; OpenCV goes through the shim.

Port scope: module functions and frozen dataclasses only (see src/tests/architecture/port_conventions.py).
File reads and writes, PDF rendering, debug stacking and logging stay in ImageUtils.
"""

from __future__ import annotations

import math
from collections.abc import Sequence  # noqa: TC003 - runtime import for port
from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike  # noqa: TC002 - runtime import for port

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
)
from src.utils.corner_geometry import compute_point_distance, order_corners

GAMMA_LEVELS = 256


@dataclass(frozen=True)
class ResizeSize:
    width: int
    height: int


@dataclass(frozen=True)
class EdgeSegment:
    start: LayoutPoint
    end: LayoutPoint


@dataclass(frozen=True)
class NearestEdge:
    distance: float
    edge_type: str


@dataclass(frozen=True)
class ContourSplit:
    corners: list[LayoutPoint]
    top: list[LayoutPoint]
    right: list[LayoutPoint]
    bottom: list[LayoutPoint]
    left: list[LayoutPoint]
    nearest_edges: list[NearestEdge]


@dataclass(frozen=True)
class PadBorder:
    top: int
    bottom: int
    left: int
    right: int


def resize_target_size(
    image_height: int,
    image_width: int,
    target_width: int | None,
    target_height: int | None,
) -> ResizeSize:
    if target_width is None:
        if target_height is None:
            msg = "a width or a height is required"
            raise ValueError(msg)
        return ResizeSize(
            int(image_width * target_height / image_height), target_height
        )
    if target_height is None:
        return ResizeSize(target_width, int(image_height * target_width / image_width))
    return ResizeSize(target_width, target_height)


def resize_image(image: MatLike, width: int, height: int) -> MatLike:
    if height == image.shape[0] and width == image.shape[1]:
        return image
    return cv2.resize(image, [width, height])


def normalize_image(image: MatLike, alpha: int, beta: int, norm_type: int) -> MatLike:
    # Over every channel, as the original image.max() == image.min() check did.
    if np.amin(image) == np.amax(image):
        return image
    return cv2.normalize(image, None, alpha, beta, norm_type)


def gamma_lookup_table(gamma: float) -> list[int]:
    inv_gamma = 1.0 / gamma
    return [int(((level / 255.0) ** inv_gamma) * 255) for level in range(GAMMA_LEVELS)]


def adjust_gamma(image: MatLike, gamma: float) -> MatLike:
    table = [[value] for value in gamma_lookup_table(gamma)]
    return cv2.LUT(image, np.array(table, "uint8"))


def copy_make_border_constant(image: MatLike, border: PadBorder, value: int) -> MatLike:
    # cv2 takes dst before value, so dst is passed as None to reach the value.
    return cv2.copyMakeBorder(
        image,
        border.top,
        border.bottom,
        border.left,
        border.right,
        cv2.BORDER_CONSTANT,
        None,
        value,
    )


def pad_range_from_center(
    input_height: int, input_width: int, padding_width: int, padding_height: int
) -> PadBorder:
    return PadBorder(
        padding_height,
        padding_height + input_height,
        padding_width,
        padding_width + input_width,
    )


def pad_image_from_center(
    image: MatLike, padding_width: int, padding_height: int = 0, value: int = 255
) -> MatLike:
    return copy_make_border_constant(
        image,
        PadBorder(padding_height, padding_height, padding_width, padding_width),
        value,
    )


def clip_zone_to_bounds(
    zone_start: LayoutPoint, zone_end: LayoutPoint, width: int, height: int
) -> list[list[float]]:
    return [
        [min(width, max(0, zone_start.x)), min(height, max(0, zone_start.y))],
        [min(width, max(0, zone_end.x)), min(height, max(0, zone_end.y))],
    ]


def rotate_image(image: MatLike, rotation: int) -> MatLike:
    return cv2.rotate(image, rotation)


def rotate_keep_shape(image: MatLike, rotation: int) -> MatLike:
    image_height = image.shape[0]
    image_width = image.shape[1]
    rotated = cv2.rotate(image, rotation)
    return resize_image(rotated, image_width, image_height)


def overlay_image(image1: MatLike, image2: MatLike, transparency: float) -> MatLike:
    return cv2.addWeighted(image1, transparency, image2, 1 - transparency, 0)


def extract_contours_from_find_result(
    found: tuple[Sequence[MatLike], MatLike],
) -> Sequence[MatLike]:
    # The pinned OpenCV returns (contours, hierarchy); anything else is refused, as the HEAD wrapper did.
    if len(found) != 2:
        msg = f"findContours must return (contours, hierarchy), got {len(found)} values"
        raise RuntimeError(msg)
    contours, _hierarchy = found
    return contours


def point_segment_distance(
    point: LayoutPoint, start: LayoutPoint, end: LayoutPoint
) -> float:
    # The same projection GEOS uses for point-to-segment distance, so shapely results match.
    dx = end.x - start.x
    dy = end.y - start.y
    if dx == 0.0 and dy == 0.0:
        return compute_point_distance(point, start)
    length_squared = dx * dx + dy * dy
    ratio = ((point.x - start.x) * dx + (point.y - start.y) * dy) / length_squared
    if ratio <= 0.0:
        return compute_point_distance(point, start)
    if ratio >= 1.0:
        return compute_point_distance(point, end)
    side = ((start.y - point.y) * dx - (start.x - point.x) * dy) / length_squared
    return abs(side) * math.sqrt(length_squared)


def _edge_rank(candidate: NearestEdge) -> int:
    # Rank of the edge name in alphabetical order: BOTTOM, LEFT, RIGHT, TOP.
    if candidate.edge_type == "BOTTOM":
        return 0
    if candidate.edge_type == "LEFT":
        return 1
    if candidate.edge_type == "RIGHT":
        return 2
    return 3


def nearest_edge(point: LayoutPoint, edges: list[EdgeSegment]) -> NearestEdge:
    candidates = [
        NearestEdge(point_segment_distance(point, edge.start, edge.end), edge_type)
        for edge, edge_type in zip(edges, ["TOP", "RIGHT", "BOTTOM", "LEFT"])  # noqa: B905
    ]
    distances = [candidate.distance for candidate in candidates]
    shortest = min(distances)
    winners = [candidate for candidate in candidates if candidate.distance == shortest]
    # Ties go to the alphabetically first edge name, as min over (distance, name) does.
    return min(winners, key=_edge_rank)


def _should_reverse(start: LayoutPoint, edge: list[LayoutPoint]) -> bool:
    for head, tail in zip(edge[:1], edge[-1:]):  # noqa: B905
        return compute_point_distance(start, tail) < compute_point_distance(start, head)
    return False


def reversed_points(points: list[LayoutPoint]) -> list[LayoutPoint]:
    reversed_list: list[LayoutPoint] = []
    for point in points:
        reversed_list.insert(0, point)
    return reversed_list


def _with_corners(
    start: LayoutPoint, edge: list[LayoutPoint], end: LayoutPoint
) -> list[LayoutPoint]:
    points = [start]
    for point in edge:
        points.append(point)  # noqa: PERF402 - python2ts has no list concatenation
    points.append(end)
    return points


def _ordered_edge(segment: EdgeSegment, edge: list[LayoutPoint]) -> list[LayoutPoint]:
    kept = reversed_points(edge) if _should_reverse(segment.start, edge) else edge
    return _with_corners(segment.start, kept, segment.end)


def split_contour_on_corners(
    patch_corners: list[LayoutPoint], source_contour: list[LayoutPoint]
) -> ContourSplit:
    quad = order_corners(patch_corners)
    top_edge = EdgeSegment(quad.top_left, quad.top_right)
    right_edge = EdgeSegment(quad.top_right, quad.bottom_right)
    bottom_edge = EdgeSegment(quad.bottom_right, quad.bottom_left)
    left_edge = EdgeSegment(quad.bottom_left, quad.top_left)
    edges = [top_edge, right_edge, bottom_edge, left_edge]
    top: list[LayoutPoint] = []
    right: list[LayoutPoint] = []
    bottom: list[LayoutPoint] = []
    left: list[LayoutPoint] = []
    nearest_edges: list[NearestEdge] = []
    for boundary_point in source_contour:
        found = nearest_edge(boundary_point, edges)
        nearest_edges.append(found)
        if found.edge_type == "TOP":
            top.append(boundary_point)
        elif found.edge_type == "RIGHT":
            right.append(boundary_point)
        elif found.edge_type == "BOTTOM":
            bottom.append(boundary_point)
        else:
            left.append(boundary_point)
    return ContourSplit(
        [quad.top_left, quad.top_right, quad.bottom_right, quad.bottom_left],
        _ordered_edge(top_edge, top),
        _ordered_edge(right_edge, right),
        _ordered_edge(bottom_edge, bottom),
        _ordered_edge(left_edge, left),
        nearest_edges,
    )


def layout_points(pairs: list[tuple[float, float]]) -> list[LayoutPoint]:
    return [LayoutPoint(x, y) for x, y in pairs]


def split_edge_points(split: ContourSplit) -> dict[str, list[LayoutPoint]]:
    return {
        "TOP": split.top,
        "RIGHT": split.right,
        "BOTTOM": split.bottom,
        "LEFT": split.left,
    }
