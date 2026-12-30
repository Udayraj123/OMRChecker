# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
import pytest

from src.processors.constants import ScannerType
from src.processors.internal.canny_corners import find_canny_corners


def _edges_with_rectangle(top: int, left: int, bottom: int, right: int) -> np.ndarray:
    edges = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(edges, (left, top), (right, bottom), 255, 2)
    return edges


def test_blank_edges_have_no_corners() -> None:
    edges = np.zeros((40, 50), dtype=np.uint8)
    assert find_canny_corners(edges, ScannerType.PATCH_DOT) is None


def test_dot_scanner_uses_the_axis_aligned_bounding_rectangle() -> None:
    edges = _edges_with_rectangle(20, 30, 80, 120)
    found = find_canny_corners(edges, ScannerType.PATCH_DOT)
    assert found is not None
    rows, cols = np.nonzero(edges)
    # boundingRect's far side is exclusive, so the corners sit one pixel past the last edge pixel.
    left, right = int(cols.min()), int(cols.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    corners = np.asarray(found.ordered_patch_corners).tolist()
    assert sorted((int(x), int(y)) for x, y in corners) == sorted(
        [(left, top), (left, bottom), (right, top), (right, bottom)]
    )


def test_line_scanner_rotates_the_rectangle_to_its_minimum_area() -> None:
    edges = np.zeros((120, 160), dtype=np.uint8)
    box = np.array([[40, 30], [120, 50], [100, 100], [20, 80]], dtype=np.int32)
    cv2.polylines(edges, [box], isClosed=True, color=255, thickness=2)
    found = find_canny_corners(edges, ScannerType.PATCH_LINE)
    assert found is not None
    assert len(found.ordered_patch_corners) == 4


def test_unsupported_scanner_type_is_refused() -> None:
    edges = _edges_with_rectangle(20, 30, 80, 120)
    with pytest.raises(ValueError, match="Unsupported scanner type"):
        find_canny_corners(edges, "UNSUPPORTED")


def test_nearest_edges_align_with_the_contour_points() -> None:
    edges = _edges_with_rectangle(20, 30, 80, 120)
    found = find_canny_corners(edges, ScannerType.PATCH_DOT)
    assert found is not None
    contour_points = np.squeeze(found.largest_contour)
    assert len(found.nearest_edges) == len(contour_points)
    assert {nearest.edge_type for nearest in found.nearest_edges} <= {
        "TOP",
        "RIGHT",
        "BOTTOM",
        "LEFT",
    }
