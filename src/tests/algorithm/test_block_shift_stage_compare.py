# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Stage compare: classical SIFT vs ML block-shift on the alignment sample."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.block_shift_estimator import (
    MlBlockShiftEstimator,
    SiftBlockShiftEstimator,
    apply_template_alignment_with_estimator,
    clear_block_shift_model_cache,
)
from src.algorithm.template.template import Template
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


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "reference.png").is_file(),
    reason="alignment sample missing",
)
def test_first_divergent_stage_is_block_shifts_when_ml_replaces_sift(
    tmp_path: Path,
) -> None:
    """Estimators nudge boxes only; first possible divergence is scan-box shifts."""
    clear_block_shift_model_cache()
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    page_path = ALIGNMENT_SAMPLE / "omr-1.png"
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, tuning)

    train_template = Template(ALIGNMENT_SAMPLE / "template.json", tuning)
    page_for_train, _colored_train, file_template = train_template.apply_preprocessors(
        SheetContext.create_for_file(page_path, tuning),
        raw_gray.copy(),
        None if raw_colored is None else raw_colored.copy(),
    )
    reference = file_template.alignment["gray_alignment_image"]
    page_resized, reference_resized = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_for_train, reference
    )
    layout = BlockShiftTemplateLayout(
        margins=file_template.alignment["margins"],
        max_displacement=int(file_template.alignment["maxDisplacement"]),
        field_blocks=file_template.field_blocks,
    )
    train_pairs = []
    for shift in ((0, 0), (2, -1), (-1, 2), (3, 0), (-2, -1)):
        train_pairs.extend(
            iter_block_shift_training_pairs(
                page_gray=page_resized,
                reference_gray=reference_resized,
                layout=layout,
                shift_xy=shift,
            )
        )
    settings = BlockShiftTrainingSettings(
        steps=40,
        batch_size=8,
        input_size=TINY,
        max_shift_px=float(layout.max_displacement),
        seed=0,
    )
    model, _history = train_block_shift_model(train_pairs, settings)
    weights = tmp_path / "block_shift.pt"
    save_block_shift_weights(
        model,
        weights,
        {"input_size": TINY, "max_shift_px": settings.max_shift_px},
    )

    sift_template = Template(ALIGNMENT_SAMPLE / "template.json", tuning)
    page_sift, colored_sift, sift_file = sift_template.apply_preprocessors(
        SheetContext.create_for_file(page_path, tuning),
        raw_gray.copy(),
        None if raw_colored is None else raw_colored.copy(),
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
    np.testing.assert_array_equal(page_sift, page_ml)

    page_sift_out, colored_sift_out, sift_file = (
        apply_template_alignment_with_estimator(
            page_sift,
            colored_sift,
            sift_file,
            tuning,
            estimator=SiftBlockShiftEstimator(),
        )
    )
    page_ml_out, colored_ml_out, ml_file = apply_template_alignment_with_estimator(
        page_ml,
        colored_ml,
        ml_file,
        ml_tuning,
        estimator=MlBlockShiftEstimator(
            model, input_size=TINY, max_shift_px=settings.max_shift_px
        ),
    )

    # Estimators must not warp the page.
    np.testing.assert_array_equal(page_sift_out, page_ml_out)

    sift_shifts = [
        list(box.shifts) for field in sift_file.all_fields for box in field.scan_boxes
    ]
    ml_shifts = [
        list(box.shifts) for field in ml_file.all_fields for box in field.scan_boxes
    ]
    shift_diff_count = sum(
        1 for sift, ml in zip(sift_shifts, ml_shifts, strict=True) if sift != ml
    )

    resp_sift, _raw_sift = sift_file.read_omr_response(
        page_sift_out, colored_sift_out, page_path
    )
    resp_ml, _raw_ml = ml_file.read_omr_response(page_ml_out, colored_ml_out, page_path)
    response_diff_count = sum(1 for key in resp_sift if resp_sift[key] != resp_ml[key])

    report = {
        "shift_diff_count": shift_diff_count,
        "response_diff_count": response_diff_count,
        "first_divergent_stage": (
            "none"
            if shift_diff_count == 0 and response_diff_count == 0
            else "block_shifts"
            if shift_diff_count > 0
            else "responses"
        ),
    }
    (tmp_path / "stage_compare.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    # Probe net is short-trained; shifts may match or differ. Image stage never diverges.
    assert report["first_divergent_stage"] in {"none", "block_shifts", "responses"}
    if response_diff_count > 0:
        assert shift_diff_count > 0
