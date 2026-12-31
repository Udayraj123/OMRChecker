# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""SIFT/ML disagreement veto picks higher NCC or null."""

from __future__ import annotations

import numpy as np

from src.ml.block_shift_confidence import select_block_shift_with_veto
from src.ml.block_shift_training import translate_gray_crop


def test_veto_keeps_ml_when_near_sift() -> None:
    reference = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    page = translate_gray_crop(reference, (3, -1))
    chosen = select_block_shift_with_veto(
        page,
        reference,
        ml_shift=(3, -1),
        sift_shift=(2, -1),
        max_agree_px=2,
        min_confidence=0.2,
    )
    assert chosen == (3, -1)


def test_veto_picks_higher_ncc_on_disagreement() -> None:
    reference = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    true_shift = (4, 2)
    page = translate_gray_crop(reference, true_shift)
    chosen = select_block_shift_with_veto(
        page,
        reference,
        ml_shift=(4, 2),
        sift_shift=(-6, 5),
        max_agree_px=1,
        min_confidence=0.2,
    )
    assert chosen == (4, 2)


def test_veto_returns_null_when_both_weak() -> None:
    page = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    reference = np.full((40, 40), 180, dtype=np.uint8)
    chosen = select_block_shift_with_veto(
        page,
        reference,
        ml_shift=(7, 7),
        sift_shift=(-7, -7),
        max_agree_px=1,
        min_confidence=0.9,
    )
    assert chosen == (0, 0)


def test_veto_without_sift_uses_ml_or_null_by_confidence() -> None:
    reference = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    page = translate_gray_crop(reference, (2, 1))
    assert select_block_shift_with_veto(
        page,
        reference,
        ml_shift=(2, 1),
        sift_shift=None,
        max_agree_px=2,
        min_confidence=0.2,
    ) == (2, 1)
    # Unrelated crops → low NCC → null when gated.
    noise_page = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    flat_reference = np.full((40, 40), 200, dtype=np.uint8)
    assert select_block_shift_with_veto(
        noise_page,
        flat_reference,
        ml_shift=(2, 1),
        sift_shift=None,
        max_agree_px=2,
        min_confidence=0.5,
    ) == (0, 0)
