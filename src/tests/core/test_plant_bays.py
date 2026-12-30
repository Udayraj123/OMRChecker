# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Plant bay topology: kind → bay is owned by run_log.plant_bays."""

from __future__ import annotations

from src.core.run_log.plant_bays import (
    COLLECTOR_BAY,
    SPLIT_BAY,
    TRACK_BARCODE,
    TRACK_BUBBLES_DETECT,
    TRACK_BUBBLES_INTERPRET,
    TRACK_OCR,
    bay_for_kind,
    located_bay,
    plant_bay_host_rules,
    routed_destination,
    track_for_kind,
)
from src.tests.typed_access import as_dict
from src.visualizers.bay_activity import bay_activity_host_bundle


def test_bay_for_kind_belt_order() -> None:
    assert bay_for_kind("omr.file.read_image") is None
    assert bay_for_kind("omr.file.preprocessing") is None
    assert bay_for_kind("omr.file.preprocessor.CropOnMarkers") == "pp.CropOnMarkers"
    assert bay_for_kind("omr.file.detection.bubbles_threshold") == TRACK_BUBBLES_DETECT
    assert bay_for_kind("omr.file.detection") == SPLIT_BAY
    assert bay_for_kind("omr.file.template_alignment") == SPLIT_BAY
    assert bay_for_kind("omr.file.interpretation.ocr") == TRACK_OCR
    assert bay_for_kind("omr.file.interpretation.barcode") == TRACK_BARCODE
    assert (
        bay_for_kind("omr.file.interpretation.bubbles_threshold")
        == TRACK_BUBBLES_INTERPRET
    )
    assert (
        bay_for_kind("omr.file.interpretation.bubbles_threshold.threshold_calculation")
        == TRACK_BUBBLES_INTERPRET
    )
    assert bay_for_kind("omr.file.interpretation") == COLLECTOR_BAY
    assert bay_for_kind("omr.file.evaluation.score_calculation") == "evaluate"
    # Output generation follows its located event: evaluate only for scored sheets.
    assert bay_for_kind("omr.file.output_generation.save_results") is None
    rules = as_dict(plant_bay_host_rules())
    assert rules["detect_prefixes"] == ["omr.file.detection"]
    assert rules["interpret_prefixes"] == ["omr.file.interpretation"]
    assert COLLECTOR_BAY in rules["stations"]
    assert TRACK_BUBBLES_DETECT in rules["stations"]
    assert TRACK_BUBBLES_INTERPRET in rules["stations"]
    assert rules["next_track_after"] == {TRACK_BUBBLES_DETECT: TRACK_BUBBLES_INTERPRET}


def test_track_for_kind_and_collector_id() -> None:
    assert track_for_kind("omr.file.detection.ocr") == TRACK_OCR
    assert COLLECTOR_BAY == "collector"


def test_located_and_routed_helpers() -> None:
    assert located_bay({"attrs": {"bay": SPLIT_BAY}}) == SPLIT_BAY
    assert located_bay({"attrs": {"bay": TRACK_BUBBLES_DETECT}}) == TRACK_BUBBLES_DETECT
    assert located_bay({"bay": "evaluate"}) == "evaluate"
    assert located_bay({"bay": "collector"}) == COLLECTOR_BAY
    assert located_bay({"attrs": {}}) is None
    assert routed_destination({"destination": "Errors"}) == "Errors"
    assert routed_destination({"attrs": {}}) == "Results"


def test_host_bundle_includes_plant_bay_rules() -> None:
    bundle = bay_activity_host_bundle()
    assert bundle["plant_bays"] == plant_bay_host_rules()
    assert "omr.file.read_image" in bundle["plant_bays"]["no_move_kinds"]  # type: ignore[index]
