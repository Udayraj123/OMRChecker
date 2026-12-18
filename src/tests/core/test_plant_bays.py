# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Plant bay topology: kind → bay is owned by run_log.plant_bays."""

from __future__ import annotations

from src.core.run_log.plant_bays import (
    ANSWERS_BAY,
    TRACK_BARCODE,
    TRACK_BUBBLES,
    TRACK_OCR,
    bay_for_kind,
    located_bay,
    normalize_answers_bay,
    plant_bay_host_rules,
    routed_destination,
    track_for_kind,
)
from src.visualizers.bay_activity import bay_activity_host_bundle


def test_bay_for_kind_belt_order() -> None:
    assert bay_for_kind("omr.file.read_image") is None
    assert bay_for_kind("omr.file.preprocessing") is None
    assert bay_for_kind("omr.file.preprocessor.CropOnMarkers") == "pp.CropOnMarkers"
    assert bay_for_kind("omr.file.detection.bubbles_threshold") == "detect"
    assert bay_for_kind("omr.file.interpretation.ocr") == TRACK_OCR
    assert bay_for_kind("omr.file.interpretation.barcode") == TRACK_BARCODE
    assert bay_for_kind("omr.file.interpretation.bubbles_threshold") == TRACK_BUBBLES
    assert (
        bay_for_kind("omr.file.interpretation.bubbles_threshold.threshold_calculation")
        == ANSWERS_BAY
    )
    assert bay_for_kind("omr.file.interpretation") == ANSWERS_BAY
    assert bay_for_kind("omr.file.evaluation.score_calculation") == "evaluate"
    assert bay_for_kind("omr.file.output_generation.save_results") == "evaluate"
    rules = plant_bay_host_rules()
    assert rules["detect_prefixes"] == ["omr.file.detection"]
    assert rules["interpret_prefixes"] == ["omr.file.interpretation"]
    assert ANSWERS_BAY in rules["stations"]
    assert TRACK_BUBBLES in rules["stations"]


def test_track_for_kind_and_collector_alias() -> None:
    assert track_for_kind("omr.file.detection.ocr") == TRACK_OCR
    assert normalize_answers_bay("interpret") == ANSWERS_BAY
    assert normalize_answers_bay("answers") == ANSWERS_BAY
    assert normalize_answers_bay("fields") == ANSWERS_BAY
    assert normalize_answers_bay("collector") == ANSWERS_BAY
    assert normalize_answers_bay("detect") == "detect"
    assert ANSWERS_BAY == "collector"


def test_located_and_routed_helpers() -> None:
    assert located_bay({"attrs": {"bay": "detect"}}) == "detect"
    assert located_bay({"attrs": {"bay": TRACK_BUBBLES}}) == TRACK_BUBBLES
    assert located_bay({"bay": "evaluate"}) == "evaluate"
    # Legacy collector aliases normalize to the topology station id.
    assert located_bay({"attrs": {"bay": "fields"}}) == ANSWERS_BAY
    assert located_bay({"attrs": {"bay": "answers"}}) == ANSWERS_BAY
    assert located_bay({"attrs": {"bay": "interpret"}}) == ANSWERS_BAY
    assert located_bay({"bay": "collector"}) == ANSWERS_BAY
    assert routed_destination({"destination": "Errors"}) == "Errors"
    assert routed_destination({"attrs": {}}) == "Results"


def test_host_bundle_includes_plant_bay_rules() -> None:
    bundle = bay_activity_host_bundle()
    assert bundle["plant_bays"] == plant_bay_host_rules()
    assert "omr.file.read_image" in bundle["plant_bays"]["no_move_kinds"]  # type: ignore[index]
