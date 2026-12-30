# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Smoke: alignment sample + config.block_shift.json with a local/review checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.algorithm.template.alignment.block_shift_estimator import (
    clear_block_shift_model_cache,
)
from src.core.process_sheet import process_sheet
from src.utils.parsing import open_config_with_defaults

pytest.importorskip("torch")

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")
REVIEW_WEIGHTS = Path("outputs/ml/block_shift_review/template-shifts/block_shift.pt")
OMR2 = ALIGNMENT_SAMPLE / "omr-2.jpeg"
SIBLING_CONFIG = ALIGNMENT_SAMPLE / "config.block_shift.json"


def _resolve_trained_weights() -> Path | None:
    local = ALIGNMENT_SAMPLE / "block_shift.pt"
    if local.is_file():
        return local
    if REVIEW_WEIGHTS.is_file():
        return REVIEW_WEIGHTS
    return None


@pytest.mark.skipif(not OMR2.is_file(), reason="alignment omr-2 missing")
@pytest.mark.skipif(
    not SIBLING_CONFIG.is_file(), reason="config.block_shift.json missing"
)
def test_alignment_sample_block_shift_config_runs_process_sheet(
    tmp_path: Path,
) -> None:
    """Sibling enablement config + checkpoint must load and finish a sheet.

    Checkpoint quality varies; this gates wiring (not a fixed Booklet_No oracle).
    Missing weights skip so CI stays green without torch checkpoints.
    """
    weights = _resolve_trained_weights()
    if weights is None:
        pytest.skip("no block_shift.pt in sample dir or review outputs")

    clear_block_shift_model_cache()
    config_path = tmp_path / "config.json"
    sibling = json.loads(SIBLING_CONFIG.read_text(encoding="utf-8"))
    sibling["extensions"]["training"]["block_shift_corrector"]["weights"] = str(
        weights.resolve()
    )
    sibling["outputs"]["show_image_level"] = 0
    config_path.write_text(json.dumps(sibling), encoding="utf-8")

    result = process_sheet(
        image=OMR2,
        template_json=ALIGNMENT_SAMPLE / "template.json",
        config_json=config_path,
        output_dir=tmp_path / "out",
    )

    assert "Booklet_No" in result.response
    assert isinstance(result.response["Booklet_No"], str)


def test_config_block_shift_json_schema_loads() -> None:
    if not SIBLING_CONFIG.is_file():
        pytest.skip("config.block_shift.json missing")
    loaded = open_config_with_defaults(
        SIBLING_CONFIG, {"outputMode": "default", "debug": False}
    )
    settings = loaded.extensions.training.block_shift_corrector
    assert settings.enabled is True
    assert settings.weights == "block_shift.pt"
    assert settings.input_size == 64
    assert settings.minConfidence == pytest.approx(0.35)
    assert settings.siftVeto.enabled is True
