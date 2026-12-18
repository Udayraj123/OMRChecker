# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Synthetic block-shift pairs: page zone vs optional gray_alignment_image zone.

An external alignment image makes training a match-to-reference problem (same inputs
SIFT sees). Without it, only the shifted page crop is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.algorithm.template.alignment.alignment_zone import (
    AlignmentZone,
    extract_alignment_zone,
    resolve_block_alignment_margins,
    resolve_block_max_displacement,
    zone_from_field_block_geometry,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from cv2.typing import MatLike


@dataclass(frozen=True)
class BlockShiftTrainingPair:
    """One supervised example for a field-block shift estimator."""

    page_crop: MatLike
    reference_crop: MatLike | None
    shift_xy: tuple[int, int]
    zone: AlignmentZone


@dataclass(frozen=True)
class BlockShiftTemplateLayout:
    """Template alignment knobs shared by SIFT inference and ML training."""

    margins: Mapping[str, float]
    max_displacement: int
    # FieldBlock (or test doubles); typed Any to avoid Protocol invariance vs dict attrs.
    field_blocks: Sequence[Any]


def translate_gray_crop(crop: MatLike, shift_xy: tuple[int, int]) -> MatLike:
    """Move crop content by (dx, dy) pixels; border replicate (no paste-on-page)."""
    dx, dy = shift_xy
    height, width = crop.shape[:2]
    matrix = np.asarray(
        [[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32
    )
    return cv2.warpAffine(
        crop,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def resolve_holdout_probe_index(
    probe_count: int, *, requested: int | None
) -> int | None:
    """Default: last probe when there are 2+; ``None`` means train on every probe."""
    if probe_count < 1:
        msg = f"probe_count must be >= 1, got {probe_count}"
        raise ValueError(msg)
    if requested is None:
        return probe_count - 1 if probe_count >= 2 else None
    index = requested if requested >= 0 else probe_count + requested
    if index < 0 or index >= probe_count:
        msg = f"holdout index {requested} out of range for {probe_count} probe(s)"
        raise ValueError(msg)
    return index


def sample_shift_xy_uniform(
    *, max_displacement: int, rng: np.random.Generator
) -> tuple[int, int]:
    """Integer (dx, dy) uniform in the inclusive square [-max, +max]^2."""
    if max_displacement < 0:
        msg = f"max_displacement must be >= 0, got {max_displacement}"
        raise ValueError(msg)
    dx = int(rng.integers(-max_displacement, max_displacement + 1))
    dy = int(rng.integers(-max_displacement, max_displacement + 1))
    return dx, dy


# Curriculum: half-bubble and full-bubble targets; after this many unique shifts,
# allow repeating uniform samples to fill the rest of the batch.
_CURRICULUM_HALF_BUBBLE_DIVISOR = 2
_CURRICULUM_UNIFORM_ACCEPT_AFTER_FRACTION = 2

# Photometric augment (training only).
_JPEG_QUALITY_MIN = 35
_JPEG_QUALITY_MAX = 85
_BLUR_PROBABILITY = 0.85
_BLUR_KSIZES = (3, 5)


def sample_block_shift_curriculum(
    *,
    max_displacement: int,
    bubble_size_px: int,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Mix identity, bubble-scaled targets, and full-budget uniform shifts.

    Labels are known synthetics - not SIFT. Bubble-scaled samples stress
    ~0.5-1.0 bubble errors; uniform samples fill the rest of maxDisplacement.
    """
    if count < 1:
        msg = f"count must be >= 1, got {count}"
        raise ValueError(msg)
    bubble = max(1, int(bubble_size_px))
    cap = max(0, int(max_displacement))
    half = max(1, min(cap, bubble // _CURRICULUM_HALF_BUBBLE_DIVISOR))
    full = max(1, min(cap, bubble))
    bubble_scaled = [
        (half, 0),
        (-half, 0),
        (0, half),
        (0, -half),
        (full, 0),
        (-full, 0),
        (0, full),
        (0, -full),
        (half, half),
        (-half, -half),
        (full, -half),
        (-full, half),
    ]
    shifts: list[tuple[int, int]] = [(0, 0)]
    for shift in bubble_scaled:
        if len(shifts) >= count:
            break
        clamped = (
            int(np.clip(shift[0], -cap, cap)),
            int(np.clip(shift[1], -cap, cap)),
        )
        if clamped not in shifts:
            shifts.append(clamped)
    accept_repeats_after = count // _CURRICULUM_UNIFORM_ACCEPT_AFTER_FRACTION
    while len(shifts) < count:
        candidate = sample_shift_xy_uniform(max_displacement=cap, rng=rng)
        if candidate not in shifts or len(shifts) > accept_repeats_after:
            shifts.append(candidate)
    return shifts[:count]


def apply_photometric_augment(crop: MatLike, *, rng: np.random.Generator) -> MatLike:
    """Light JPEG + blur so match-to-reference is not a pure geometry cue."""
    working = np.ascontiguousarray(crop)
    if working.ndim == 2:
        encode_input = working
    else:
        encode_input = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    quality = int(rng.integers(_JPEG_QUALITY_MIN, _JPEG_QUALITY_MAX))
    _ok, encoded = cv2.imencode(
        ".jpg", encode_input, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        decoded = encode_input.copy()
    if decoded.shape[:2] != working.shape[:2]:
        decoded = cv2.resize(
            decoded,
            (working.shape[1], working.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    if rng.random() < _BLUR_PROBABILITY:
        ksize = int(rng.choice(_BLUR_KSIZES))
        decoded = cv2.GaussianBlur(decoded, (ksize, ksize), 0)
    if working.ndim == 2:
        return decoded.astype(np.uint8)
    return cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)


def make_block_shift_training_pair(
    *,
    page_gray: MatLike,
    reference_gray: MatLike | None,
    zone: AlignmentZone,
    shift_xy: tuple[int, int],
    photometric_rng: np.random.Generator | None = None,
) -> BlockShiftTrainingPair:
    """Crop the shared zone; shift only the page crop; keep reference as the anchor."""
    page_crop = extract_alignment_zone(page_gray, zone)
    reference_crop = (
        None if reference_gray is None else extract_alignment_zone(reference_gray, zone)
    )
    if reference_crop is not None and reference_crop.shape[:2] != page_crop.shape[:2]:
        reference_crop = cv2.resize(
            reference_crop,
            (page_crop.shape[1], page_crop.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    shifted_page = translate_gray_crop(page_crop, shift_xy)
    if photometric_rng is not None:
        shifted_page = apply_photometric_augment(shifted_page, rng=photometric_rng)
    return BlockShiftTrainingPair(
        page_crop=shifted_page,
        reference_crop=reference_crop,
        shift_xy=shift_xy,
        zone=zone,
    )


def _standardize_channel(channel: MatLike, input_size: int) -> np.ndarray:
    resized = cv2.resize(
        channel, (input_size, input_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    return (resized - resized.mean()) / (resized.std() + 1e-6)


def stack_block_shift_model_input(
    pair: BlockShiftTrainingPair, *, input_size: int
) -> np.ndarray:
    """Float channels: page always; reference second when the alignment image exists."""
    channels = [_standardize_channel(pair.page_crop, input_size)]
    if pair.reference_crop is not None:
        channels.append(_standardize_channel(pair.reference_crop, input_size))
    return np.stack(channels).astype(np.float32)


def iter_block_shift_training_pairs(
    *,
    page_gray: MatLike,
    reference_gray: MatLike | None,
    layout: BlockShiftTemplateLayout,
    shift_xy: tuple[int, int],
    photometric_rng: np.random.Generator | None = None,
) -> list[BlockShiftTrainingPair]:
    """One training pair per alignable field block (maxDisplacement > 0).

    Pass the preprocessed ``gray_alignment_image`` as ``reference_gray`` when the
    template has ``alignment.referenceImage`` — that is the same crop SIFT uses.
    """
    pairs: list[BlockShiftTrainingPair] = []
    for field_block in layout.field_blocks:
        block_alignment = field_block.alignment or {}
        max_displacement = resolve_block_max_displacement(
            block_alignment, layout.max_displacement
        )
        if max_displacement == 0:
            continue
        margins = resolve_block_alignment_margins(block_alignment, layout.margins)
        zone = zone_from_field_block_geometry(
            field_block.bounding_box_origin,
            field_block.bounding_box_dimensions,
            margins,
        )
        pairs.append(
            make_block_shift_training_pair(
                page_gray=page_gray,
                reference_gray=reference_gray,
                zone=zone,
                shift_xy=shift_xy,
                photometric_rng=photometric_rng,
            )
        )
    return pairs
