# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import dataclasses
import logging

import cv2
import numpy as np
import pytest

from src.processors.constants import ScannerType
from src.processors.internal.canny_corners import find_canny_corners
from src.processors.internal.CropOnDotLines import log_canny_split
from src.utils.image_ops import NearestEdge
from src.utils.logger import logger


@pytest.fixture(autouse=True)
def debug_logs_enabled():
    # The default config turns debug off, and an earlier in-process run can leave the shared logger changed.
    logger.set_log_levels({"debug": True})
    yield
    logger.reset_log_levels()


def _rectangle_edges() -> np.ndarray:
    edges = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(edges, (30, 20), (120, 80), 255, 2)
    return edges


def test_split_logs_the_nearest_edge_of_every_contour_point(
    caplog: pytest.LogCaptureFixture,
) -> None:
    found = find_canny_corners(_rectangle_edges(), ScannerType.PATCH_DOT)
    assert found is not None
    with caplog.at_level(logging.DEBUG):
        log_canny_split(found)
    debug_lines = [r for r in caplog.records if "nearest_edge_type=" in r.getMessage()]
    assert len(debug_lines) == len(found.nearest_edges)


def test_empty_edge_is_reported_as_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    found = find_canny_corners(_rectangle_edges(), ScannerType.PATCH_DOT)
    assert found is not None
    # No contour point is nearest to TOP, which is what the original warning reported.
    emptied = dataclasses.replace(
        found,
        nearest_edges=[
            NearestEdge(n.distance, "RIGHT" if n.edge_type == "TOP" else n.edge_type)
            for n in found.nearest_edges
        ],
    )
    with caplog.at_level(logging.WARNING):
        log_canny_split(emptied)
    assert any(
        "No closest points found for TOP" in r.getMessage() for r in caplog.records
    )
