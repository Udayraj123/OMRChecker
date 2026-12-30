# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""L-shaped corner marker tip finder."""

from __future__ import annotations

import cv2
import numpy as np


def find_l_corner_tip(
    binary_patch: np.ndarray,
    *,
    morph_kernel: tuple[int, int] = (3, 3),
) -> tuple[float, float] | None:
    """Return the farthest contour point from the centroid (L tip heuristic)."""
    if binary_patch.size == 0:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel)
    cleaned = cv2.morphologyEx(binary_patch, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    contours, _hierarchy = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 8:
        return None
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    center = np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]
    )
    points = contour.reshape(-1, 2).astype(np.float64)
    tip = points[int(np.argmax(np.linalg.norm(points - center, axis=1)))]
    return float(tip[0]), float(tip[1])
