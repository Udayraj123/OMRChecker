# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.process_sheet import process_sheet
from src.core.sheet_result import SheetResult
from src.utils import constants

SAMPLE_DIR = Path("samples/1-mobile-camera")
SAMPLE_IMAGE = SAMPLE_DIR / "MobileCamera" / "sheet1.jpg"
SAMPLE_TEMPLATE = SAMPLE_DIR / "template.json"
SAMPLE_CONFIG = SAMPLE_DIR / "config.json"
MARKER_SAMPLE_DIR = Path("samples/2-omr-marker")
MARKER_SAMPLE_IMAGE = MARKER_SAMPLE_DIR / "ScanBatch2" / "camscanner-2.jpg"


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_returns_typed_sheet_result(tmp_path: Path) -> None:
    result = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_TEMPLATE,
        config_json=SAMPLE_CONFIG,
        evaluation_json=None,
        output_dir=tmp_path,
    )
    assert isinstance(result, SheetResult)
    assert result.file_id == "sheet1.jpg"
    assert result.error_code is None
    assert "Roll" in result.response
    assert result.response["Roll"] == "E503110026"
    assert result.is_multi_marked is False
    assert result.diagnosis is None


@pytest.mark.skipif(not MARKER_SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_scores_with_evaluation_json(tmp_path: Path) -> None:
    result = process_sheet(
        image=MARKER_SAMPLE_IMAGE,
        template_json=MARKER_SAMPLE_DIR / "template.json",
        config_json=MARKER_SAMPLE_DIR / "config.json",
        evaluation_json=MARKER_SAMPLE_DIR / "evaluation.json",
        output_dir=tmp_path,
    )

    assert result.error_code is None
    assert result.score == 55.0
    assert result.evaluation_meta is not None


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_error_when_evaluation_json_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        process_sheet(
            image=SAMPLE_IMAGE,
            template_json=SAMPLE_TEMPLATE,
            config_json=SAMPLE_CONFIG,
            evaluation_json=tmp_path / "missing-evaluation.json",
            output_dir=tmp_path,
        )


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_reports_no_marker_error_for_blank_sheet(tmp_path: Path) -> None:
    blank_image_path = tmp_path / "blank.jpg"
    cv2.imwrite(str(blank_image_path), np.full((600, 800), 255, dtype=np.uint8))

    result = process_sheet(
        image=blank_image_path,
        template_json=SAMPLE_TEMPLATE,
        config_json=SAMPLE_CONFIG,
        evaluation_json=None,
        output_dir=tmp_path,
    )

    assert result.error_code == constants.ERROR_CODES.NO_MARKER_ERR
    assert result.response == {}
    assert result.score is None
    assert result.diagnosis is not None
    assert result.diagnosis.stage == "preprocess.CropPage"
    assert result.diagnosis.code == "PAGE_NOT_FOUND"
    assert any(
        "GLOBAL_PAGE_THRESHOLD" in action
        for action in result.diagnosis.suggested_actions
    )


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_diagnoses_unreadable_image(tmp_path: Path) -> None:
    unreadable_image_path = tmp_path / "unreadable.jpg"
    unreadable_image_path.write_bytes(b"not an image")

    result = process_sheet(
        image=unreadable_image_path,
        template_json=SAMPLE_TEMPLATE,
        config_json=SAMPLE_CONFIG,
        evaluation_json=None,
        output_dir=tmp_path,
    )

    assert result.error_code == constants.ERROR_CODES.NO_MARKER_ERR
    assert result.diagnosis is not None
    assert result.diagnosis.stage == "io"
    assert result.diagnosis.code == "IMAGE_READ_FAILED"


@pytest.mark.skipif(not MARKER_SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_diagnoses_missing_marker(tmp_path: Path) -> None:
    blank_image_path = tmp_path / "blank-marker.jpg"
    cv2.imwrite(str(blank_image_path), np.full((1200, 900), 255, dtype=np.uint8))

    result = process_sheet(
        image=blank_image_path,
        template_json=MARKER_SAMPLE_DIR / "template.json",
        config_json=MARKER_SAMPLE_DIR / "config.json",
        evaluation_json=None,
        output_dir=tmp_path,
    )

    assert result.error_code == constants.ERROR_CODES.NO_MARKER_ERR
    assert result.diagnosis is not None
    assert result.diagnosis.stage == "preprocess.CropOnMarkers"
    assert result.diagnosis.code == "MARKER_NOT_FOUND"
    assert any("margins" in action for action in result.diagnosis.suggested_actions)


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_error_when_image_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        process_sheet(
            image=tmp_path / "missing.jpg",
            template_json=SAMPLE_TEMPLATE,
            config_json=SAMPLE_CONFIG,
            evaluation_json=None,
            output_dir=tmp_path,
        )


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")
def test_process_sheet_leaves_no_open_files(tmp_path: Path) -> None:
    def count_open_files() -> int:
        return len(list(Path("/proc/self/fd").iterdir()))

    def process_once(run_index: int) -> None:
        process_sheet(
            image=SAMPLE_IMAGE,
            template_json=SAMPLE_TEMPLATE,
            output_dir=tmp_path / str(run_index),
        )

    process_once(0)
    open_files_before = count_open_files()
    for run_index in range(1, 4):
        process_once(run_index)

    assert count_open_files() == open_files_before
