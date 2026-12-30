# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Tiny block-shift net: trains on page+alignment crops and predicts (dx, dy)."""

from __future__ import annotations

import numpy as np
import pytest

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.ml.block_shift_model import (
    BlockShiftPredictOptions,
    BlockShiftTrainingSettings,
    build_block_shift_model,
    load_block_shift_weights,
    maybe_save_block_shift_loss_curve,
    predict_block_shift_xy,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import (
    BlockShiftTrainingPair,
    make_block_shift_training_pair,
)

pytest.importorskip("torch")

TINY = 32


def _synthetic_pairs(count: int = 8) -> list[BlockShiftTrainingPair]:
    page = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    reference = np.full((48, 48), 90, dtype=np.uint8)
    zone = AlignmentZone(4, 4, 36, 36)
    pairs: list[BlockShiftTrainingPair] = []
    for index in range(count):
        shift = ((index % 5) - 2, (index % 3) - 1)
        pairs.append(
            make_block_shift_training_pair(
                page_gray=page,
                reference_gray=reference,
                zone=zone,
                shift_xy=shift,
            )
        )
    return pairs


def test_block_shift_model_has_three_conv_stages() -> None:
    model = build_block_shift_model(in_channels=2)
    convs = [
        module for module in model.modules() if module.__class__.__name__ == "Conv2d"
    ]
    assert len(convs) == 3
    assert convs[0].out_channels == 32
    assert convs[-1].out_channels == 64


def test_train_predict_and_round_trip_weights(tmp_path) -> None:
    settings = BlockShiftTrainingSettings(
        steps=30, batch_size=4, input_size=TINY, max_shift_px=5, seed=0
    )
    pairs = _synthetic_pairs()
    model, history = train_block_shift_model(pairs, settings)
    assert len(history.losses) == 30

    weights = tmp_path / "block_shift.pt"
    save_block_shift_weights(
        model,
        weights,
        {"input_size": TINY, "max_shift_px": settings.max_shift_px},
    )
    loaded, metadata = load_block_shift_weights(weights)
    assert metadata["input_size"] == TINY

    probe = pairs[0]
    assert probe.reference_crop is not None
    predicted = predict_block_shift_xy(
        loaded,
        probe.page_crop,
        probe.reference_crop,
        BlockShiftPredictOptions(
            max_displacement=5,
            input_size=TINY,
            max_shift_px=settings.max_shift_px,
        ),
    )
    assert len(predicted) == 2
    assert all(isinstance(value, int) for value in predicted)


def test_loss_curve_saved_only_when_show_image_level_above_4(tmp_path) -> None:
    losses = [1.0, 0.5, 0.25, 0.1]
    skipped = maybe_save_block_shift_loss_curve(
        losses, tmp_path / "skip.png", show_image_level=4
    )
    assert skipped is None
    assert not (tmp_path / "skip.png").exists()

    saved = maybe_save_block_shift_loss_curve(
        losses,
        tmp_path / "loss_curve.png",
        show_image_level=5,
        smoothed_losses=[0.9, 0.6, 0.35, 0.2],
        eval_steps=[2, 4],
        eval_losses=[0.55, 0.22],
    )
    assert saved is not None
    assert saved == tmp_path / "loss_curve.png"
    assert saved.is_file()
    assert saved.stat().st_size > 0


def test_train_records_smoothed_and_eval_losses() -> None:
    settings = BlockShiftTrainingSettings(
        steps=20,
        batch_size=4,
        input_size=TINY,
        max_shift_px=5,
        seed=0,
        eval_every=5,
        ema_alpha=0.2,
        eval_batch_size=4,
    )
    pairs = _synthetic_pairs()
    _model, history = train_block_shift_model(pairs, settings, eval_pairs=pairs[:4])
    assert len(history.losses) == 20
    assert len(history.smoothed_losses) == 20
    assert history.eval_steps == [5, 10, 15, 20]
    assert len(history.eval_losses) == 4
