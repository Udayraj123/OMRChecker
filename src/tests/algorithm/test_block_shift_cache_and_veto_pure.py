# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Block-shift model/estimator cache identity and side-effect-free SIFT veto."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.algorithm.template.alignment.block_shift_estimator import (
    BlockShiftEstimateRequest,
    MlBlockShiftEstimator,
    _try_sift_shift,
    clear_block_shift_model_cache,
    load_cached_block_shift_model,
    resolve_block_shift_estimator,
)
from src.algorithm.template.template import Template
from src.ml.block_shift_model import (
    BlockShiftTrainingSettings,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import make_block_shift_training_pair
from src.ml.weights_cache import resolve_weights_path
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.exceptions import InputConfigurationError

pytest.importorskip("torch")

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")
TINY = 32


def _tiny_weights(tmp_path: Path) -> Path:
    page = np.arange(TINY * TINY, dtype=np.uint8).reshape(TINY, TINY)
    reference = np.full((TINY, TINY), 50, dtype=np.uint8)
    zone = AlignmentZone(2, 2, 28, 28)
    pairs = [
        make_block_shift_training_pair(
            page_gray=page,
            reference_gray=reference,
            zone=zone,
            shift_xy=shift,
        )
        for shift in ((0, 0), (1, -1), (-2, 1), (2, 0))
    ]
    settings = BlockShiftTrainingSettings(
        steps=20, batch_size=4, input_size=TINY, max_shift_px=5, seed=1
    )
    model, _history = train_block_shift_model(pairs, settings)
    weights = tmp_path / "block_shift.pt"
    save_block_shift_weights(
        model, weights, {"input_size": TINY, "max_shift_px": settings.max_shift_px}
    )
    return weights


def test_load_cached_block_shift_model_returns_same_object(tmp_path: Path) -> None:
    clear_block_shift_model_cache()
    weights = _tiny_weights(tmp_path)
    first_model, first_meta = load_cached_block_shift_model(weights)
    second_model, second_meta = load_cached_block_shift_model(weights)
    assert first_model is second_model
    assert first_meta is second_meta
    clear_block_shift_model_cache()
    third_model, _third_meta = load_cached_block_shift_model(weights)
    assert third_model is not first_model


def test_resolve_estimator_reuses_cached_ml_instance(tmp_path: Path) -> None:
    clear_block_shift_model_cache()
    weights = _tiny_weights(tmp_path)
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    tuning.extensions.training.block_shift_corrector.enabled = True
    tuning.extensions.training.block_shift_corrector.weights = str(weights)
    tuning.extensions.training.block_shift_corrector.input_size = TINY
    template = Template(ALIGNMENT_SAMPLE / "template.json", tuning)
    first = resolve_block_shift_estimator(template)
    second = resolve_block_shift_estimator(template)
    assert isinstance(first, MlBlockShiftEstimator)
    assert first is second


def test_try_sift_shift_does_not_write_scan_boxes() -> None:
    """Veto path must not mutate boxes; ML writes the final choice later."""
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    template = Template(ALIGNMENT_SAMPLE / "template.json", tuning)
    field_block = next(
        block for block in template.field_blocks if block.name == "Booklet_No"
    )
    box = field_block.fields[0].scan_boxes[0]
    box.shifts = [9, 9]
    page_zone = np.zeros((40, 40), dtype=np.uint8)
    reference_zone = np.zeros((40, 40), dtype=np.uint8)
    request = BlockShiftEstimateRequest(
        field_block=field_block,
        page_zone_gray=page_zone,
        reference_zone_gray=reference_zone,
        max_displacement=5,
        margins={"top": 1, "right": 1, "bottom": 1, "left": 1},
        config=tuning,
    )
    _try_sift_shift(request)
    assert box.shifts == [9, 9]


def test_weights_path_required_message_uses_setting_name(tmp_path: Path) -> None:
    with pytest.raises(InputConfigurationError, match=r"my\.feature\.weights"):
        resolve_weights_path(
            "",
            config_path=tmp_path / "config.json",
            setting_name="my.feature.weights",
        )
