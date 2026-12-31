# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""apply_template_alignment uses resolve_block_shift_estimator (ML when enabled)."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.block_shift_estimator import (
    clear_block_shift_model_cache,
)
from src.algorithm.template.alignment.template_alignment import apply_template_alignment
from src.algorithm.template.template import Template
from src.core.process_sheet import process_sheet
from src.ml.block_shift_model import (
    BlockShiftTrainingSettings,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import (
    BlockShiftTemplateLayout,
    iter_block_shift_training_pairs,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.image import ImageUtils
from src.utils.sheet_context import SheetContext

pytest.importorskip("torch")

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")
TINY = 32


def _train_weights(tmp_path: Path) -> Path:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    page_path = ALIGNMENT_SAMPLE / "omr-1.png"
    template = Template(ALIGNMENT_SAMPLE / "template.json", tuning)
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, tuning)
    page_gray, _colored, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(page_path, tuning), raw_gray, raw_colored
    )
    reference = file_template.alignment["gray_alignment_image"]
    page_resized, reference_resized = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_gray, reference
    )
    layout = BlockShiftTemplateLayout(
        margins=file_template.alignment["margins"],
        max_displacement=int(file_template.alignment["maxDisplacement"]),
        field_blocks=file_template.field_blocks,
    )
    pairs = []
    for shift in ((0, 0), (2, -1), (-1, 2), (3, 0)):
        pairs.extend(
            iter_block_shift_training_pairs(
                page_gray=page_resized,
                reference_gray=reference_resized,
                layout=layout,
                shift_xy=shift,
            )
        )
    settings = BlockShiftTrainingSettings(
        steps=25,
        batch_size=8,
        input_size=TINY,
        max_shift_px=float(layout.max_displacement),
        seed=0,
    )
    model, _history = train_block_shift_model(pairs, settings)
    weights = tmp_path / "block_shift.pt"
    save_block_shift_weights(
        model,
        weights,
        {"input_size": TINY, "max_shift_px": settings.max_shift_px},
    )
    return weights


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "reference.png").is_file(),
    reason="alignment sample missing",
)
def test_apply_template_alignment_uses_ml_when_flag_enabled(tmp_path: Path) -> None:
    clear_block_shift_model_cache()
    weights = _train_weights(tmp_path)
    page_path = ALIGNMENT_SAMPLE / "omr-1.png"

    sift_tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    sift_tuning.outputs.show_image_level = 0
    sift_template = Template(ALIGNMENT_SAMPLE / "template.json", sift_tuning)
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, sift_tuning)
    page_sift, colored_sift, sift_file = sift_template.apply_preprocessors(
        SheetContext.create_for_file(page_path, sift_tuning),
        raw_gray.copy(),
        None if raw_colored is None else raw_colored.copy(),
    )
    _page, _colored, sift_file = apply_template_alignment(
        page_sift, colored_sift, sift_file, sift_tuning
    )

    ml_tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    ml_tuning.outputs.show_image_level = 0
    ml_tuning.extensions.training.block_shift_corrector.enabled = True
    ml_tuning.extensions.training.block_shift_corrector.weights = str(weights)
    ml_tuning.extensions.training.block_shift_corrector.input_size = TINY
    ml_template = Template(ALIGNMENT_SAMPLE / "template.json", ml_tuning)
    page_ml, colored_ml, ml_file = ml_template.apply_preprocessors(
        SheetContext.create_for_file(page_path, ml_tuning),
        raw_gray.copy(),
        None if raw_colored is None else raw_colored.copy(),
    )
    _page_ml, _colored_ml, ml_file = apply_template_alignment(
        page_ml, colored_ml, ml_file, ml_tuning
    )

    sift_shifts = [
        tuple(box.shifts) for field in sift_file.all_fields for box in field.scan_boxes
    ]
    ml_shifts = [
        tuple(box.shifts) for field in ml_file.all_fields for box in field.scan_boxes
    ]
    assert len(sift_shifts) == len(ml_shifts)
    # Short probe training need not match SIFT; resolve must still produce integer shifts.
    assert all(
        isinstance(shift[0], int) and isinstance(shift[1], int) for shift in ml_shifts
    )


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "omr-1.png").is_file(),
    reason="alignment sample missing",
)
def test_process_sheet_accepts_enabled_block_shift_corrector(tmp_path: Path) -> None:
    clear_block_shift_model_cache()
    weights = _train_weights(tmp_path)
    sample_config = json.loads(
        (ALIGNMENT_SAMPLE / "config.json").read_text(encoding="utf-8")
    )
    sample_config["extensions"] = {
        "training": {
            "block_shift_corrector": {
                "enabled": True,
                "weights": str(weights),
                "input_size": TINY,
            }
        }
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(sample_config), encoding="utf-8")
    output_dir = tmp_path / "out"

    process_sheet(
        image=ALIGNMENT_SAMPLE / "omr-1.png",
        template_json=ALIGNMENT_SAMPLE / "template.json",
        config_json=config_path,
        output_dir=output_dir,
    )

    results = list(output_dir.rglob("Results_*.csv"))
    assert results, "expected Results CSV from process_sheet with ML block-shift on"
