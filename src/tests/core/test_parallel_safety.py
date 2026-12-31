# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from src.algorithm.template.detection.bubbles_threshold.file_runner import (
    BubblesThresholdFileRunner,
)
from src.algorithm.template.template import Template
from src.core.process_sheet import process_sheet_with_template
from src.schemas.defaults import CONFIG_DEFAULTS

if TYPE_CHECKING:
    from src.core.sheet_result import SheetResult

SAMPLE_DIR = Path("samples/3-answer-key/weighted-answers")
SAMPLE_TEMPLATE = SAMPLE_DIR / "template.json"
SHEET_A = SAMPLE_DIR / "images" / "adrian_omr.png"
SHEET_B = SAMPLE_DIR / "images" / "adrian_omr_2.png"

pytestmark = pytest.mark.skipif(
    not (SHEET_A.is_file() and SHEET_B.is_file()), reason="sample images missing"
)


def build_shared_template(output_dir: Path) -> Template:
    template = Template(SAMPLE_TEMPLATE, CONFIG_DEFAULTS)
    template.reset_and_setup_for_directory(output_dir)
    return template


def process_one_sheet(template: Template, sheet: Path) -> SheetResult:
    return process_sheet_with_template(
        file_path=sheet,
        template=template,
        evaluation_config=None,
        output_mode="default",
    ).result


def process_in_fresh_template(sheet: Path, output_dir: Path) -> SheetResult:
    return process_one_sheet(build_shared_template(output_dir), sheet)


def test_sample_sheets_have_distinct_responses(tmp_path: Path) -> None:
    result_a = process_in_fresh_template(SHEET_A, tmp_path)
    result_b = process_in_fresh_template(SHEET_B, tmp_path)
    assert result_a.response != result_b.response


def test_processing_leaves_template_layout_unchanged(tmp_path: Path) -> None:
    template = build_shared_template(tmp_path)
    layout_before = template.template_layout

    process_one_sheet(template, SHEET_A)

    assert template.template_layout is layout_before


def test_interleaved_sheets_match_isolated_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_a = process_in_fresh_template(SHEET_A, tmp_path)
    expected_b = process_in_fresh_template(SHEET_B, tmp_path)

    template = build_shared_template(tmp_path)
    original_detection = BubblesThresholdFileRunner.run_field_level_detection
    interleaved_results: list[SheetResult] = []
    pending_interleaves = [SHEET_B]
    fields_before_interleave = len(template.all_fields) - 1
    detected_fields_count = 0

    def detect_after_processing_other_sheet(
        self, field, gray_image, colored_image
    ) -> object:
        nonlocal detected_fields_count
        detected_fields_count += 1
        # Interleave just before sheet A's last field so earlier fields are at risk.
        if pending_interleaves and detected_fields_count > fields_before_interleave:
            other_sheet = pending_interleaves.pop()
            interleaved_results.append(process_one_sheet(template, other_sheet))
        return original_detection(self, field, gray_image, colored_image)

    monkeypatch.setattr(
        BubblesThresholdFileRunner,
        "run_field_level_detection",
        detect_after_processing_other_sheet,
    )
    result_a = process_one_sheet(template, SHEET_A)

    assert interleaved_results == [expected_b]
    assert result_a == expected_a


def test_threaded_sheets_match_isolated_results(tmp_path: Path) -> None:
    expected = {
        SHEET_A: process_in_fresh_template(SHEET_A, tmp_path),
        SHEET_B: process_in_fresh_template(SHEET_B, tmp_path),
    }
    template = build_shared_template(tmp_path)
    sheets = [SHEET_A, SHEET_B] * 4

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(lambda sheet: process_one_sheet(template, sheet), sheets)
        )

    assert results == [expected[sheet] for sheet in sheets]
