# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""SheetResult.to_json is the shared serialize path for HTTP, PWA, and adapters."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.process_sheet import process_sheet
from src.core.sheet_diagnosis import SheetDiagnosis
from src.core.sheet_result import SheetResult

SAMPLE_DIR = Path("samples/1-mobile-camera")
SAMPLE_IMAGE = SAMPLE_DIR / "MobileCamera" / "sheet1.jpg"
GROUPING_DIR = Path("samples/3-answer-key/using-image-grouping")
GROUPING_IMAGE = GROUPING_DIR / "angle-1.jpg"


def test_to_json_keeps_null_score_without_evaluation() -> None:
    result = SheetResult(
        file_id="sheet1.jpg",
        response={"q1": "A"},
        raw_response={"q1": "A"},
        score=None,
        evaluation_meta=None,
    )
    payload = result.to_json()
    assert payload["score"] is None
    assert payload["key_present"] is False
    assert payload["evaluation_meta"] is None
    assert payload["overlay"] is None
    assert payload["file_id"] == "sheet1.jpg"
    assert payload["response"] == {"q1": "A"}


def test_to_json_includes_diagnosis_json() -> None:
    diagnosis = SheetDiagnosis(
        stage="preprocess",
        code="NO_MARKER",
        message="missing markers",
        suggested_actions=["check CropOnMarkers"],
        details={"attempted": 1},
    )
    result = SheetResult(
        file_id="blank.jpg",
        response={},
        raw_response={},
        error_code=1,
        diagnosis=diagnosis,
    )
    payload = result.to_json()
    assert payload["diagnosis"] == diagnosis.to_json()


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_without_evaluation_serializes_null_score(tmp_path: Path) -> None:
    result = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_DIR / "template.json",
        config_json=SAMPLE_DIR / "config.json",
        evaluation_json=None,
        output_dir=tmp_path,
    )
    assert result.score is None
    assert result.to_json()["score"] is None


@pytest.mark.skipif(not GROUPING_IMAGE.is_file(), reason="sample image missing")
def test_keyed_sheet_meta_includes_explanation_rows_without_export_flag(
    tmp_path: Path,
) -> None:
    """Samples often set should_explain_scoring only; rows must still be on the result."""
    evaluation = (GROUPING_DIR / "evaluation.json").read_text(encoding="utf-8")
    assert "should_export_explanation_csv" not in evaluation

    result = process_sheet(
        image=GROUPING_IMAGE,
        template_json=GROUPING_DIR / "template.json",
        config_json=GROUPING_DIR / "config.json",
        evaluation_json=GROUPING_DIR / "evaluation.json",
        output_dir=tmp_path,
    )
    assert result.score is not None
    assert result.evaluation_meta is not None
    rows = result.evaluation_meta["explanation_rows"]
    assert isinstance(rows, list)
    assert len(rows) >= 2
    assert "Question" in rows[0]
    assert "Marked" in rows[0]
    assert "Answer(s)" in rows[0]
    payload = result.to_json()
    assert payload["key_present"] is True
    assert payload["evaluation_meta"]["explanation_rows"] == rows
    questions_meta = payload["evaluation_meta"]["questions_meta"]
    first_question = next(iter(questions_meta))
    assert questions_meta[first_question]["question"] == first_question
    assert payload["overlay"] is not None
    assert len(payload["overlay"]) > 0
