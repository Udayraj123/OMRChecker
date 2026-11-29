# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""CropPage soft-fail and colored-Canny options."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from dotmap import DotMap

from src.processors.CropPage import CropPage
from src.processors.exceptions import SheetDetectionError
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.debug_images import DebugImages


def _crop_page(options: dict | None = None, *, tuning=None) -> CropPage:
    return CropPage(
        {"morphKernel": [10, 10], **(options or {})},
        relative_dir=".",
        debug_images=DebugImages(tuning or CONFIG_DEFAULTS),
        default_processing_image_shape=(100, 100),
    )


def test_crop_page_fails_when_boundary_missing() -> None:
    with pytest.raises(SheetDetectionError, match="Paper boundary not found"):
        _crop_page({"shouldFailIfPageNotFound": True}).apply_filter(
            np.full((100, 100), 255, dtype=np.uint8),
            None,
            template=None,
            file_path="blank.jpg",
        )


def test_crop_page_soft_fail_returns_input() -> None:
    blank = np.full((120, 80), 200, dtype=np.uint8)
    out, colored, _template = _crop_page(
        {"shouldFailIfPageNotFound": False}
    ).apply_filter(blank, None, template=None, file_path="blank.jpg")
    assert colored is None
    np.testing.assert_array_equal(out, blank)


def test_use_colored_canny_defaults_false() -> None:
    assert _crop_page().use_colored_canny is False


def test_use_colored_canny_can_enable() -> None:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()))
    tuning.outputs.colored_outputs_enabled = True
    assert (
        _crop_page({"useColoredCanny": True}, tuning=tuning).use_colored_canny is True
    )
