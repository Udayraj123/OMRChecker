# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Harder synthetic block-shift curriculum: full displacement disk + photometry."""

from __future__ import annotations

import numpy as np

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.ml.block_shift_training import (
    apply_photometric_augment,
    make_block_shift_training_pair,
    sample_block_shift_curriculum,
    sample_shift_xy_uniform,
)


def test_sample_shift_xy_uniform_stays_inside_max_displacement() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        dx, dy = sample_shift_xy_uniform(max_displacement=15, rng=rng)
        assert abs(dx) <= 15
        assert abs(dy) <= 15


def test_sample_shift_xy_uniform_covers_near_full_budget() -> None:
    rng = np.random.default_rng(1)
    samples = [
        sample_shift_xy_uniform(max_displacement=15, rng=rng) for _ in range(500)
    ]
    max_component = max(max(abs(dx), abs(dy)) for dx, dy in samples)
    assert max_component >= 12


def test_curriculum_includes_bubble_scaled_and_full_disk_shifts() -> None:
    rng = np.random.default_rng(2)
    shifts = sample_block_shift_curriculum(
        max_displacement=15,
        bubble_size_px=15,
        count=40,
        rng=rng,
    )
    assert len(shifts) == 40
    assert (0, 0) in shifts
    manhattans = [abs(dx) + abs(dy) for dx, dy in shifts]
    assert max(manhattans) >= 10
    # Bubble-scaled band: at least one shift near ~1 bubble on an axis.
    assert any(max(abs(dx), abs(dy)) >= 7 for dx, dy in shifts)


def test_photometric_augment_preserves_shape_and_changes_pixels() -> None:
    crop = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    rng = np.random.default_rng(3)
    augmented = apply_photometric_augment(crop, rng=rng)
    assert augmented.shape == crop.shape
    assert augmented.dtype == np.uint8
    assert not np.array_equal(augmented, crop)


def test_training_pair_can_apply_photometry_after_shift() -> None:
    page = np.arange(40 * 40, dtype=np.uint8).reshape(40, 40)
    reference = np.full((40, 40), 80, dtype=np.uint8)
    zone = AlignmentZone(4, 4, 28, 28)
    plain = make_block_shift_training_pair(
        page_gray=page,
        reference_gray=reference,
        zone=zone,
        shift_xy=(5, -3),
    )
    hard = make_block_shift_training_pair(
        page_gray=page,
        reference_gray=reference,
        zone=zone,
        shift_xy=(5, -3),
        photometric_rng=np.random.default_rng(4),
    )
    assert hard.shift_xy == (5, -3)
    assert hard.reference_crop is not None
    assert plain.reference_crop is not None
    np.testing.assert_array_equal(hard.reference_crop, plain.reference_crop)
    assert not np.array_equal(hard.page_crop, plain.page_crop)
