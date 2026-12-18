# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Hold-out probe selection and reference-as-page training pairs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.ml.block_shift_training import (
    BlockShiftTemplateLayout,
    iter_block_shift_training_pairs,
    resolve_holdout_probe_index,
)


def test_resolve_holdout_defaults_to_last_when_multiple() -> None:
    assert resolve_holdout_probe_index(3, requested=None) == 2
    assert resolve_holdout_probe_index(1, requested=None) is None
    assert resolve_holdout_probe_index(3, requested=0) == 0
    assert resolve_holdout_probe_index(3, requested=-1) == 2


def test_reference_as_page_pairs_use_reference_for_both_channels() -> None:
    reference = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    layout = BlockShiftTemplateLayout(
        margins={"top": 0, "bottom": 0, "left": 0, "right": 0},
        max_displacement=5,
        field_blocks=[
            SimpleNamespace(
                alignment={"maxDisplacement": 5},
                bounding_box_origin=(2, 2),
                bounding_box_dimensions=(18, 18),
                bubble_dimensions=[5, 5],
            )
        ],
    )
    pairs = iter_block_shift_training_pairs(
        page_gray=reference,
        reference_gray=reference,
        layout=layout,
        shift_xy=(2, -1),
    )
    assert len(pairs) == 1
    assert pairs[0].reference_crop is not None
    assert pairs[0].page_crop.shape == pairs[0].reference_crop.shape
    # Unshifted reference crop equals the zone; page crop is translated.
    np.testing.assert_array_equal(pairs[0].reference_crop, reference[2:20, 2:20])
    assert not np.array_equal(pairs[0].page_crop, pairs[0].reference_crop)


def test_holdout_index_helper_rejects_oob() -> None:
    try:
        resolve_holdout_probe_index(2, requested=5)
    except ValueError as error:
        assert "holdout" in str(error).lower()
    else:
        msg = "expected ValueError"
        raise AssertionError(msg)
