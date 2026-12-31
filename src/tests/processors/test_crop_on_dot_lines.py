# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""CropOnDotLines error and selector branches, driven through apply_filter.

The sample pages are the ones the sample tests use. Branches no sample reaches (the reverse-order
edge, the blur-size refusals) are covered with the same page and one changed option.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

if TYPE_CHECKING:
    from src.processors.internal.CropOnPatchesCommon import CropOnPatchesCommon

from src.processors.CropOnMarkers import CropOnMarkers
from src.processors.exceptions import SheetDetectionError
from src.processors.internal.CropOnDotLines import CropOnDotLines
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.debug_images import DebugImages
from src.utils.exceptions import InputConfigurationError

SAMPLES = Path(__file__).resolve().parents[3] / "samples"
JOY_CHOPRA = SAMPLES / "community" / "JoyChopra1298"
FOUR_DOTS = SAMPLES / "experimental" / "1-timelines-and-dots" / "four-dots"


def _options(sample_dir: Path) -> dict:
    template = json.loads((sample_dir / "template.json").read_text())
    return next(
        deepcopy(p["options"])
        for p in template["preProcessors"]
        if p["name"] == "CropOnMarkers"
    )


def _cropper(
    sample_dir: Path, tuning: dict | None = None
) -> tuple[CropOnPatchesCommon, tuple[int, int]]:
    options = _options(sample_dir)
    options.setdefault("tuningOptions", {}).update(tuning or {})
    shape = tuple(options["processingImageShape"])
    cropper = CropOnMarkers(
        options,
        relative_dir=".",
        debug_images=DebugImages(CONFIG_DEFAULTS),
        default_processing_image_shape=shape,
    ).marker_cropper
    return cropper, shape


def _page(sample_dir: Path, image_name: str, shape: tuple[int, int]) -> np.ndarray:
    gray = cv2.imread(str(sample_dir / image_name), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"sample page {image_name} is readable"
    return cv2.resize(gray, (shape[1], shape[0]))


def _blank(shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, 255, dtype=np.uint8)


def test_line_path_blank_page_raises_marker_line_not_found() -> None:
    cropper, shape = _cropper(JOY_CHOPRA)
    with pytest.raises(SheetDetectionError) as error:
        cropper.apply_filter(_blank(shape), None, None, "blank.jpg")
    assert error.value.code == "MARKER_LINE_NOT_FOUND"


def test_line_path_refuses_blur_kernel_larger_than_the_zone() -> None:
    cropper, shape = _cropper(JOY_CHOPRA, {"lineBlurKernel": [5000, 5000]})
    page = _page(JOY_CHOPRA, "JEE Mains OMR 1.jpg", shape)
    with pytest.raises(
        InputConfigurationError, match="smaller than provided lineBlurKernel"
    ):
        cropper.apply_filter(page, None, None, "JEE Mains OMR 1.jpg")


def test_line_path_inner_edge_selector_takes_the_reverse_order_branch() -> None:
    # The default selectors pick outer edges; LINE_INNER_EDGE on leftLine selects the opposite
    # edge, which is not the target edge, so the contour and destination line are reversed.
    default_cropper, shape = _cropper(JOY_CHOPRA)
    inner_cropper, _ = _cropper(JOY_CHOPRA)
    for zone in inner_cropper.scan_zones:
        if zone["zonePreset"] == "leftLine":
            zone["zoneDescription"]["selector"] = "LINE_INNER_EDGE"
    page = _page(JOY_CHOPRA, "JEE Mains OMR 1.jpg", shape)
    default_out = default_cropper.apply_filter(page, None, None, "JEE Mains OMR 1.jpg")[
        0
    ]
    inner_out = inner_cropper.apply_filter(page, None, None, "JEE Mains OMR 1.jpg")[0]
    # The inner edge moves the warped page, so the output shape changes with it.
    assert default_out.shape != inner_out.shape


def test_dot_path_refuses_blur_kernel_larger_than_the_zone() -> None:
    cropper, shape = _cropper(FOUR_DOTS, {"dotBlurKernel": [5000, 5000]})
    page = _page(FOUR_DOTS, "omr-four-dots.jpg", shape)
    with pytest.raises(
        InputConfigurationError, match="smaller than provided dotBlurKernel"
    ):
        cropper.apply_filter(page, None, None, "omr-four-dots.jpg")


def test_dot_path_blank_page_raises_marker_dot_not_found() -> None:
    cropper, shape = _cropper(FOUR_DOTS)
    with pytest.raises(SheetDetectionError) as error:
        cropper.apply_filter(_blank(shape), None, None, "blank.jpg")
    assert error.value.code == "MARKER_DOT_NOT_FOUND"


def test_unknown_scanner_type_is_refused() -> None:
    # The template schema only produces the patch scanner types, so the defensive branch is
    # reached by calling the contour step directly with a type it does not know.
    cropper, _shape = _cropper(JOY_CHOPRA)
    assert isinstance(cropper, CropOnDotLines)
    zone = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(zone, (10, 10), (100, 100), 255, -1)
    with pytest.raises(ValueError, match="Unsupported scanner type: BOGUS"):
        cropper.find_corners_and_contours_map_using_canny(
            (0, 0),
            zone,
            {
                "scannerType": "BOGUS",
                "label": "leftLine",
                "origin": [0, 0],
                "dimensions": [120, 120],
            },
        )
