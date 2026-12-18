# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""block_shift_corrector config flag: off by default; ML resolver when enabled."""

from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.algorithm.template.alignment.block_shift_estimator import (
    MlBlockShiftEstimator,
    NullBlockShiftEstimator,
    SiftBlockShiftEstimator,
    clear_block_shift_model_cache,
    resolve_block_shift_estimator,
)
from src.ml.block_shift_model import (
    BlockShiftTrainingSettings,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import make_block_shift_training_pair
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import open_config_with_defaults

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("torch")

TINY = 32


def test_block_shift_corrector_defaults_disabled() -> None:
    settings = CONFIG_DEFAULTS.extensions.training.block_shift_corrector
    assert settings.enabled is False
    assert settings.weights == ""
    assert settings.input_size == 64
    assert settings.minConfidence == 0.0
    assert settings.siftVeto.enabled is False
    assert settings.siftVeto.maxAgreePx == 2


def test_config_schema_accepts_block_shift_corrector_flag(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "extensions": {
                    "training": {
                        "block_shift_corrector": {
                            "enabled": True,
                            "weights": "block.pt",
                            "input_size": 48,
                            "minConfidence": 0.55,
                            "siftVeto": {"enabled": True, "maxAgreePx": 3},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = open_config_with_defaults(
        config_path, {"outputMode": "default", "debug": False}
    )
    assert loaded.extensions.training.block_shift_corrector.enabled is True
    assert loaded.extensions.training.block_shift_corrector.weights == "block.pt"
    assert loaded.extensions.training.block_shift_corrector.input_size == 48
    assert loaded.extensions.training.block_shift_corrector.minConfidence == 0.55
    assert loaded.extensions.training.block_shift_corrector.siftVeto.enabled is True
    assert loaded.extensions.training.block_shift_corrector.siftVeto.maxAgreePx == 3


def _tiny_weights(tmp_path: Path) -> Path:
    page = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    reference = np.full((40, 40), 50, dtype=np.uint8)
    zone = AlignmentZone(2, 2, 30, 30)
    pairs = [
        make_block_shift_training_pair(
            page_gray=page,
            reference_gray=reference,
            zone=zone,
            shift_xy=(dx, dy),
        )
        for dx, dy in ((0, 0), (1, -1), (-2, 1), (2, 0))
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


def test_resolve_uses_ml_when_block_shift_corrector_enabled(tmp_path: Path) -> None:
    clear_block_shift_model_cache()
    weights = _tiny_weights(tmp_path)
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.extensions.training.block_shift_corrector.enabled = True
    tuning.extensions.training.block_shift_corrector.weights = str(weights)
    tuning.extensions.training.block_shift_corrector.input_size = TINY
    template = SimpleNamespace(
        tuning_config=tuning,
        alignment={"gray_alignment_image": np.zeros((8, 8), dtype=np.uint8)},
    )

    estimator = resolve_block_shift_estimator(template)

    assert isinstance(estimator, MlBlockShiftEstimator)


def test_resolve_ml_enabled_without_weights_raises() -> None:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.extensions.training.block_shift_corrector.enabled = True
    tuning.extensions.training.block_shift_corrector.weights = ""
    template = SimpleNamespace(
        tuning_config=tuning,
        alignment={"gray_alignment_image": np.zeros((4, 4), dtype=np.uint8)},
    )

    with pytest.raises(
        InputConfigurationError, match=r"block_shift_corrector\.weights"
    ):
        resolve_block_shift_estimator(template)


def test_resolve_keeps_sift_when_flag_off() -> None:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    template = SimpleNamespace(
        tuning_config=tuning,
        alignment={"gray_alignment_image": np.zeros((4, 4), dtype=np.uint8)},
    )
    assert isinstance(resolve_block_shift_estimator(template), SiftBlockShiftEstimator)


def test_resolve_null_without_alignment_image_and_flag_off() -> None:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    template = SimpleNamespace(tuning_config=tuning, alignment={})
    assert isinstance(resolve_block_shift_estimator(template), NullBlockShiftEstimator)
