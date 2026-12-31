# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Match confidence for predicted block shifts (NCC after aligning to the reference)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.ml.block_shift_training import translate_gray_crop

if TYPE_CHECKING:
    from cv2.typing import MatLike


def block_shift_match_confidence(
    page_zone_gray: MatLike,
    reference_zone_gray: MatLike,
    shift_xy: tuple[int, int],
) -> float:
    """How well ``page`` matches ``reference`` translated by ``shift_xy``.

    Training synthesizes a page crop by translating content by ``shift_xy`` while
    keeping the reference crop fixed. At inference, a good prediction should make
    ``translate(reference, shift)`` look like the page zone (high NCC).
    """
    if page_zone_gray.shape[:2] != reference_zone_gray.shape[:2]:
        return 0.0
    aligned_reference = translate_gray_crop(reference_zone_gray, shift_xy)
    page = page_zone_gray.astype(np.float32)
    reference = aligned_reference.astype(np.float32)
    page = page - page.mean()
    reference = reference - reference.mean()
    denominator = float(np.linalg.norm(page) * np.linalg.norm(reference))
    if denominator < 1e-6:
        return 0.0
    return float(np.clip(np.vdot(page, reference) / denominator, -1.0, 1.0))


def select_block_shift_with_veto(  # noqa: PLR0913
    page_zone_gray: MatLike,
    reference_zone_gray: MatLike,
    *,
    ml_shift: tuple[int, int],
    sift_shift: tuple[int, int] | None,
    max_agree_px: int,
    min_confidence: float,
) -> tuple[int, int]:
    """Resolve ML vs optional SIFT using agreement, then NCC, then null.

    - No SIFT: keep ML if NCC >= min_confidence else (0, 0).
    - Agree within ``max_agree_px`` (manhattan): keep ML (still gated by confidence).
    - Disagree: pick the higher-NCC of ML and SIFT; null if winner is below threshold.
    """
    ml_confidence = block_shift_match_confidence(
        page_zone_gray, reference_zone_gray, ml_shift
    )
    if sift_shift is None:
        return ml_shift if ml_confidence >= min_confidence else (0, 0)

    disagreement = abs(ml_shift[0] - sift_shift[0]) + abs(ml_shift[1] - sift_shift[1])
    if disagreement <= max_agree_px:
        return ml_shift if ml_confidence >= min_confidence else (0, 0)

    sift_confidence = block_shift_match_confidence(
        page_zone_gray, reference_zone_gray, sift_shift
    )
    if ml_confidence >= sift_confidence:
        winner, confidence = ml_shift, ml_confidence
    else:
        winner, confidence = sift_shift, sift_confidence
    if confidence < min_confidence:
        return (0, 0)
    return (int(winner[0]), int(winner[1]))
