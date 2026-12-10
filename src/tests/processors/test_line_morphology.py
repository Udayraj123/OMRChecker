# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import numpy as np

from src.processors.internal.line_morphology import morph_line_zone


def _dark_bar_zone() -> tuple[np.ndarray, np.ndarray]:
    zone = np.full((40, 60), 200, np.uint8)
    zone[18:21, 5:55] = 40
    return zone, np.ones((3, 15), np.uint8)


def test_morph_keeps_the_zone_shape_and_removes_the_padding() -> None:
    zone, kernel = _dark_bar_zone()
    steps = morph_line_zone(zone, 0.5, 140, kernel)
    assert steps.line_morphed.shape == zone.shape


def test_morph_matches_the_recorded_python_values() -> None:
    # Values recorded from this module; the TypeScript replay pins the same numbers.
    zone, kernel = _dark_bar_zone()
    steps = morph_line_zone(zone, 0.5, 140, kernel)
    assert int(steps.line_morphed.sum()) == 573750
    assert steps.line_morphed[19].tolist()[:12] == [
        255,
        255,
        255,
        255,
        255,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    assert int(steps.darker_image[0, 0]) == 156
