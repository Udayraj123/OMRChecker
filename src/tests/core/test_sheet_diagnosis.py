# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json

from src.core.sheet_diagnosis import SheetDiagnosis


def test_sheet_diagnosis_json_round_trip() -> None:
    diagnosis = SheetDiagnosis(
        stage="preprocess.CropPage",
        code="PAGE_NOT_FOUND",
        message="Paper boundary not found",
        suggested_actions=["Check lighting", "Tune GLOBAL_PAGE_THRESHOLD"],
        details={"preprocessor": "CropPage", "threshold": 200},
    )

    encoded = json.loads(json.dumps(diagnosis.to_json()))

    assert SheetDiagnosis.parse_json(encoded) == diagnosis


def test_sheet_diagnosis_defaults_are_independent() -> None:
    first = SheetDiagnosis(stage="io", code="IMAGE_READ", message="Unreadable image")
    second = SheetDiagnosis(stage="detect", code="NO_MARKERS", message="No markers")

    first.suggested_actions.append("Upload a supported image")
    first.details["format"] = "unknown"

    assert second.suggested_actions == []
    assert second.details == {}
