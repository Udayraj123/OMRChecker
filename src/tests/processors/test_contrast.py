# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np
import pytest

from src.processors.Contrast import automatic_brightness_and_contrast


@pytest.mark.parametrize("pixel_value", [0, 128, 255])
def test_auto_contrast_preserves_uniform_image(pixel_value: int) -> None:
    image = np.full((8, 8), pixel_value, dtype=np.uint8)

    adjusted, alpha, beta = automatic_brightness_and_contrast(image)

    np.testing.assert_array_equal(adjusted, image)
    assert alpha == 1.0
    assert beta == 0.0
