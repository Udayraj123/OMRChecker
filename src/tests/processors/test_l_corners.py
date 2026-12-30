# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""L-corner tip helper (CropOnMarkers markerShape: L not wired yet)."""

from __future__ import annotations

import numpy as np

from src.processors.helpers.l_corners import find_l_corner_tip


def test_find_l_corner_tip_on_synthetic_l() -> None:
    patch = np.zeros((40, 40), dtype=np.uint8)
    patch[30:36, 5:35] = 255
    patch[5:36, 5:11] = 255
    tip = find_l_corner_tip(patch)
    assert tip is not None
    x, y = tip
    assert 0 <= x < 40
    assert 0 <= y < 40
    assert patch[max(0, int(y) - 1) : int(y) + 2, max(0, int(x) - 1) : int(x) + 2].any()


def test_find_l_corner_tip_empty_returns_none() -> None:
    assert find_l_corner_tip(np.zeros((10, 10), dtype=np.uint8)) is None
