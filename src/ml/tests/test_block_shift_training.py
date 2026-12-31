# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Block-shift training pairs: page zone vs optional alignment-image reference zone."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.algorithm.template.template import Template
from src.ml.block_shift_training import (
    BlockShiftTemplateLayout,
    BlockShiftTrainingPair,
    iter_block_shift_training_pairs,
    make_block_shift_training_pair,
    stack_block_shift_model_input,
    translate_gray_crop,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.image import ImageUtils
from src.utils.sheet_context import SheetContext

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")


def test_training_pair_with_alignment_image_keeps_reference_unshifted() -> None:
    page = np.arange(32 * 32, dtype=np.uint8).reshape(32, 32)
    reference = np.full((32, 32), 40, dtype=np.uint8)
    zone = AlignmentZone(left=4, top=4, right=20, bottom=20)

    pair = make_block_shift_training_pair(
        page_gray=page,
        reference_gray=reference,
        zone=zone,
        shift_xy=(3, -2),
    )

    assert isinstance(pair, BlockShiftTrainingPair)
    assert pair.shift_xy == (3, -2)
    assert pair.reference_crop is not None
    np.testing.assert_array_equal(pair.reference_crop, reference[4:20, 4:20])
    # Page crop moves; reference zone stays the canonical anchor (like SIFT).
    expected_page = translate_gray_crop(page[4:20, 4:20], (3, -2))
    np.testing.assert_array_equal(pair.page_crop, expected_page)


def test_training_pair_without_alignment_image_omits_reference() -> None:
    page = np.zeros((24, 24), dtype=np.uint8)
    page[8:16, 8:16] = 200
    zone = AlignmentZone(left=6, top=6, right=18, bottom=18)

    pair = make_block_shift_training_pair(
        page_gray=page,
        reference_gray=None,
        zone=zone,
        shift_xy=(1, 1),
    )

    assert pair.reference_crop is None
    assert pair.page_crop.shape == (12, 12)


def test_model_input_stacks_page_and_reference_when_present() -> None:
    page_crop = np.arange(64, dtype=np.uint8).reshape(8, 8)
    reference_crop = np.arange(64, dtype=np.uint8).reshape(8, 8)[::-1, ::-1].copy()
    pair = BlockShiftTrainingPair(
        page_crop=page_crop,
        reference_crop=reference_crop,
        shift_xy=(2, 0),
        zone=AlignmentZone(0, 0, 8, 8),
    )

    model_input = stack_block_shift_model_input(pair, input_size=8)

    assert model_input.shape == (2, 8, 8)
    assert model_input.dtype == np.float32
    assert not np.allclose(model_input[0], model_input[1])


def test_model_input_page_only_when_no_reference() -> None:
    page_crop = np.ones((8, 8), dtype=np.uint8) * 10
    pair = BlockShiftTrainingPair(
        page_crop=page_crop,
        reference_crop=None,
        shift_xy=(0, 0),
        zone=AlignmentZone(0, 0, 8, 8),
    )

    model_input = stack_block_shift_model_input(pair, input_size=8)

    assert model_input.shape == (1, 8, 8)


def test_iter_pairs_skips_zero_max_displacement_blocks() -> None:
    page = np.zeros((40, 40), dtype=np.uint8)
    reference = np.ones((40, 40), dtype=np.uint8) * 30
    blocks = [
        SimpleNamespace(
            alignment={"maxDisplacement": 0},
            bounding_box_origin=[10, 10],
            bounding_box_dimensions=[5, 5],
        ),
        SimpleNamespace(
            alignment={},
            bounding_box_origin=[12, 12],
            bounding_box_dimensions=[6, 6],
        ),
    ]
    layout = BlockShiftTemplateLayout(
        margins={"left": 1, "top": 1, "right": 1, "bottom": 1},
        max_displacement=5,
        field_blocks=blocks,
    )

    pairs = iter_block_shift_training_pairs(
        page_gray=page,
        reference_gray=reference,
        layout=layout,
        shift_xy=(2, 1),
    )

    assert len(pairs) == 1
    assert pairs[0].reference_crop is not None
    assert pairs[0].shift_xy == (2, 1)


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "reference.png").is_file(),
    reason="alignment sample missing",
)
def test_sample_alignment_image_yields_reference_crops() -> None:
    """Real template.referenceImage feeds reference_crop the same way SIFT zones do."""
    template = Template(ALIGNMENT_SAMPLE / "template.json", CONFIG_DEFAULTS)
    assert "gray_alignment_image" in template.alignment
    page_path = ALIGNMENT_SAMPLE / "omr-1.png"
    page_gray, colored = ImageUtils.read_image_util(page_path, template.tuning_config)
    page_gray, colored, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(page_path, template.tuning_config),
        page_gray,
        colored,
    )
    # Zones are in templateDimensions, same resize as apply_template_alignment.
    reference_gray = file_template.alignment["gray_alignment_image"]
    page_gray, reference_gray = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_gray, reference_gray
    )
    layout = BlockShiftTemplateLayout(
        margins=file_template.alignment["margins"],
        max_displacement=int(file_template.alignment["maxDisplacement"]),
        field_blocks=file_template.field_blocks,
    )

    pairs = iter_block_shift_training_pairs(
        page_gray=page_gray,
        reference_gray=reference_gray,
        layout=layout,
        shift_xy=(1, 0),
    )

    assert pairs
    assert all(pair.reference_crop is not None for pair in pairs)
    assert all(
        pair.reference_crop is not None
        and pair.page_crop.shape == pair.reference_crop.shape
        for pair in pairs
    )
