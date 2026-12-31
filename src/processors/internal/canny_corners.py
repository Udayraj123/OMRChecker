# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Patch corners from the canny edges of a zone, the step CropOnDotLines runs for lines and dots.

Port scope: the geometry only, with OpenCV and numpy going through the shim. Debug images and the
shift to absolute coordinates stay with the caller.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike  # noqa: TC002 - runtime import for port

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,  # noqa: TC001 - runtime for port
)
from src.processors.constants import ScannerType
from src.utils.image_ops import (
    NearestEdge,
    extract_contours_from_find_result,
    layout_points,
    split_contour_on_corners,
    split_edge_points,
)
from src.utils.point_arrays import float32_pairs, int_pairs, point_pairs
from src.utils.rectangle_points import get_rectangle_points


def patch_corners_for_scanner(
    bounding_hull: MatLike, scanner_type: str
) -> list[tuple[float, float]]:
    if scanner_type == ScannerType.PATCH_DOT:
        # Bounding rectangle will not be rotated
        x, y, w, h = cv2.boundingRect(bounding_hull)
        return float32_pairs(get_rectangle_points(x, y, w, h))
    if scanner_type == ScannerType.PATCH_LINE:
        # Rotated rectangle can correct slight rotations better; the corners are truncated to ints.
        rotated_rect = cv2.minAreaRect(bounding_hull)
        corners = cv2.boxPoints(rotated_rect)
        return float32_pairs(int_pairs(corners))  # pyright: ignore[reportArgumentType] - ndarray of corners
    msg = f"Unsupported scanner type: {scanner_type}"
    raise ValueError(msg)


@dataclass(frozen=True)
class CannyCorners:
    largest_contour: MatLike
    ordered_patch_corners: np.ndarray
    edge_contours_map: dict[str, list[LayoutPoint]]
    # One entry per contour point, in contour order, for the caller's diagnostics.
    nearest_edges: list[NearestEdge]


def find_canny_corners(canny_edges: MatLike, scanner_type: str) -> CannyCorners | None:
    contours = extract_contours_from_find_result(
        cv2.findContours(canny_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    )
    if len(contours) == 0:
        return None

    # The first of equal areas wins, as a stable descending sort does.
    largest_contour = max(contours, key=cv2.contourArea)
    bounding_contour = np.squeeze(largest_contour)
    bounding_hull = cv2.convexHull(bounding_contour)

    patch_corners = patch_corners_for_scanner(bounding_hull, scanner_type)
    split = split_contour_on_corners(
        layout_points(patch_corners), layout_points(point_pairs(bounding_contour))
    )
    ordered_patch_corners = np.array(
        [[point.x, point.y] for point in split.corners], np.float32
    )
    return CannyCorners(
        largest_contour,
        ordered_patch_corners,
        split_edge_points(split),
        split.nearest_edges,
    )
