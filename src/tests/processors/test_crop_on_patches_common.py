# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""CropOnPatchesCommon validation errors, corner selectors and the no-dot refusal."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.processors.CropOnMarkers import CropOnMarkers
from src.processors.exceptions import SheetDetectionError
from src.processors.internal.CropOnPatchesCommon import CropOnPatchesCommon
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


def _build(options: dict) -> CropOnPatchesCommon:
    shape = tuple(options["processingImageShape"])
    return CropOnMarkers(
        options,
        relative_dir=".",
        debug_images=DebugImages(CONFIG_DEFAULTS),
        default_processing_image_shape=shape,
    ).marker_cropper


def test_repeated_zone_labels_are_refused() -> None:
    options = _options(JOY_CHOPRA)
    options["scanZones"] = [
        {
            "zonePreset": "leftLine",
            "zoneDescription": deepcopy(options["leftLine"]),
        }
    ]
    with pytest.raises(InputConfigurationError, match="repeated labels"):
        _build(options)


def test_missing_zone_preset_is_refused() -> None:
    options = _options(JOY_CHOPRA)
    del options["rightLine"]
    with pytest.raises(InputConfigurationError, match="Missing a few zonePresets"):
        _build(options)


def _select(rectangle: np.ndarray, selector: str) -> list[float]:
    point = CropOnPatchesCommon.select_point_from_rectangle(rectangle, selector)
    assert point is not None, f"{selector} selects a point"
    return [float(value) for value in point]


def test_corner_selectors_pick_the_matching_rectangle_corner() -> None:
    rectangle = np.array([[0, 0], [10, 0], [10, 20], [0, 20]], dtype=np.intp)
    assert _select(rectangle, "SELECT_TOP_LEFT") == [0, 0]
    assert _select(rectangle, "SELECT_TOP_RIGHT") == [10, 0]
    assert _select(rectangle, "SELECT_BOTTOM_RIGHT") == [10, 20]
    assert _select(rectangle, "SELECT_BOTTOM_LEFT") == [0, 20]
    assert (
        CropOnPatchesCommon.select_point_from_rectangle(rectangle, "SELECT_NOTHING")
        is None
    )


def test_dot_selector_with_no_point_is_refused() -> None:
    # A real dot is found on the scan, so the refusal comes from the selector, not the dot search.
    options = _options(FOUR_DOTS)
    cropper = _build(options)
    zone_description = deepcopy(cropper.scan_zones[0]["zoneDescription"])
    zone_description["selector"] = "SELECT_NOTHING"
    shape = tuple(options["processingImageShape"])
    gray = cv2.imread(str(FOUR_DOTS / "omr-four-dots.jpg"), cv2.IMREAD_GRAYSCALE)
    assert gray is not None, "the four-dots sample must be readable"
    image = cv2.resize(gray, (shape[1], shape[0]))
    # apply_filter sets debug_image before the dot step runs; the direct call does the same.
    cropper.debug_image = image.copy()
    with pytest.raises(SheetDetectionError, match="No dot found") as error:
        cropper.find_and_select_point_from_dot(
            image, zone_description, "omr-four-dots.jpg"
        )
    assert error.value.code == "MARKER_DOT_NOT_FOUND"
