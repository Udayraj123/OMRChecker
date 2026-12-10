# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import operator
from typing import Any

import numpy as np

from src.algorithm.template.alignment.sift_matcher import SiftMatcher
from src.algorithm.template.layout.field_block.field_block_drawing import (
    FieldBlockDrawing,
)
from src.utils.debug_images import DebugLevel
from src.utils.image import ImageUtils
from src.utils.interaction import InteractionUtils
from src.utils.math import MathUtils


def find_k_nearest_anchors(origin, anchors_with_displacements, k) -> list[Any]:
    # TODO: any further optimization needed?
    sorted_by_distance = sorted(
        [
            [MathUtils.distance(origin, anchor_point), [anchor_point, displacement]]
            for anchor_point, displacement in anchors_with_displacements
        ],
        key=operator.itemgetter(0),
    )

    return [
        anchor_with_displacement
        for _distance, anchor_with_displacement in sorted_by_distance[:k]
    ]


def apply_k_nearest_interpolation_inplace(  # noqa: PLR0913
    field_block,
    block_gray_image,
    block_gray_alignment_image,
    max_displacement,
    margins,
    config,
    k=4,
) -> np.ndarray:
    field_block_name = field_block.name
    displacement_pairs = SiftMatcher.get_matches(
        field_block_name,
        block_gray_image,
        block_gray_alignment_image,
        max_displacement,
        config,
    )
    anchors_with_displacements = [
        [anchor_point, MathUtils.subtract_points(anchor_point, displaced_point)]
        for anchor_point, displaced_point in displacement_pairs
    ]
    block_image_shifts = MathUtils.subtract_points(
        [margins["left"], margins["top"]], field_block.origin
    )
    if config.outputs.show_image_level >= DebugLevel.ALIGNMENT:
        block_gray_image_before = block_gray_image.copy()

        # Shift the coordinates to the field block's origin to draw on the cropped block
        old_shifts = field_block.shifts.copy()
        field_block.shifts = block_image_shifts
        FieldBlockDrawing(field_block).draw_field_block(
            block_gray_image_before, shifted=True, thickness=2
        )
        field_block.shifts = old_shifts

    # modify bubble level shifts
    average_shifts = shift_by_field_blocks(
        field_block, block_image_shifts, anchors_with_displacements, k
    )

    if config.outputs.show_image_level >= DebugLevel.ALL:
        block_gray_image_after = block_gray_image.copy()
        old_shifts = field_block.shifts.copy()
        field_block.shifts = block_image_shifts  # MathUtils.add_points(block_image_shifts, average_shifts)
        FieldBlockDrawing(field_block).draw_field_block(
            block_gray_image_after, shifted=True, thickness=2
        )
        field_block.shifts = old_shifts

        InteractionUtils.show(
            f"Field Block shifts: {average_shifts}",
            ImageUtils.get_padded_hstack(
                [block_gray_image_before, block_gray_image_after]
            ),
        )

    # Method 2: Get affine transform on the bubble coordinates

    # Note: we've assigned shifts to scan boxes already above(shift_by_field_blocks)
    return average_shifts


def shift_by_field_blocks(
    field_block, block_image_shifts, anchors_with_displacements, k, centered=False
):
    # Take average position of all bubbles
    field_block_position = (
        np.average(
            [
                # field center
                np.average(
                    [
                        scan_box.get_shifted_position(block_image_shifts)
                        for scan_box in field.scan_boxes
                    ],
                    axis=0,
                )
                for field in field_block.fields
            ],
            axis=0,
        ).astype(np.int32)
        if centered
        else MathUtils.add_points(field_block.origin, block_image_shifts)
    )

    nearest_anchors = find_k_nearest_anchors(
        field_block_position, anchors_with_displacements, k
    )

    # Method 1: Get average displacement
    average_shifts = np.average(
        [displacement for _anchor_point, displacement in nearest_anchors],
        axis=0,
    ).astype(np.int32)

    # Shift all bubbles
    for field in field_block.fields:
        for scan_box in field.scan_boxes:
            scan_box.shifts = average_shifts

    return average_shifts
