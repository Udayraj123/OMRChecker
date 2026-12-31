# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Alignment zones match the gray_alignment_image crop math used by template alignment."""

from __future__ import annotations

import numpy as np
import pytest

from src.algorithm.template.alignment.alignment_zone import (
    AlignmentZone,
    clip_alignment_zone,
    extract_alignment_zone,
    zone_from_field_block_geometry,
)


def test_zone_from_geometry_uses_margins_around_bounding_box() -> None:
    zone = zone_from_field_block_geometry(
        bounding_box_origin=(100, 200),
        bounding_box_dimensions=(40, 60),
        margins={"left": 5, "top": 10, "right": 7, "bottom": 9},
    )

    assert zone == AlignmentZone(left=95, top=190, right=147, bottom=269)


def test_clip_alignment_zone_stays_inside_image() -> None:
    zone = AlignmentZone(left=-10, top=-5, right=50, bottom=80)

    clipped = clip_alignment_zone(zone, image_width=40, image_height=70)

    assert clipped == AlignmentZone(left=0, top=0, right=40, bottom=70)


def test_extract_alignment_zone_returns_matching_crops() -> None:
    page = np.arange(20 * 30, dtype=np.uint8).reshape(20, 30)
    reference = (page.astype(np.int16) + 3).clip(0, 255).astype(np.uint8)
    zone = AlignmentZone(left=2, top=3, right=8, bottom=9)

    page_crop = extract_alignment_zone(page, zone)
    reference_crop = extract_alignment_zone(reference, zone)

    assert page_crop.shape == (6, 6)
    assert reference_crop.shape == page_crop.shape
    np.testing.assert_array_equal(page_crop, page[3:9, 2:8])
    np.testing.assert_array_equal(reference_crop, reference[3:9, 2:8])


def test_extract_alignment_zone_rejects_empty_clip() -> None:
    page = np.zeros((10, 10), dtype=np.uint8)
    zone = AlignmentZone(left=20, top=20, right=25, bottom=25)

    with pytest.raises(ValueError, match="empty"):
        extract_alignment_zone(page, zone)
