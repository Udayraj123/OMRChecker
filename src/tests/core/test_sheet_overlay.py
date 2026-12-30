# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.process_sheet import process_sheet
from src.core.sheet_overlay import overlay_from_interpretations

SAMPLE_DIR = Path("samples/1-mobile-camera")
SAMPLE_IMAGE = SAMPLE_DIR / "MobileCamera" / "sheet1.jpg"


def test_overlay_from_interpretations_empty() -> None:
    assert overlay_from_interpretations(None) == []
    assert overlay_from_interpretations({}) == []


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_includes_json_overlay(tmp_path: Path) -> None:
    result = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_DIR / "template.json",
        config_json=SAMPLE_DIR / "config.json",
        evaluation_json=None,
        output_dir=tmp_path,
    )
    payload = result.to_json()
    assert payload["key_present"] is False
    assert payload["overlay"] is not None
    assert len(payload["overlay"]) > 0
    first = payload["overlay"][0]
    assert "field_id" in first
    assert "field_label" in first or "interpretation" in first
