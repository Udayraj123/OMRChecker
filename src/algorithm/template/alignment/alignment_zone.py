# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Shared field-block alignment zones (same crop math as gray_alignment_image)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.utils.checked_access import crop_region

if TYPE_CHECKING:
    from cv2.typing import MatLike


@dataclass(frozen=True)
class AlignmentZone:
    """Inclusive-exclusive pixel window: [left, right) x [top, bottom)."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def zone_from_field_block_geometry(
    bounding_box_origin: tuple[float, float] | list[float],
    bounding_box_dimensions: tuple[float, float] | list[float],
    margins: Mapping[str, float],
) -> AlignmentZone:
    """Margins around the block bbox — same formula as apply_template_alignment."""
    origin_x, origin_y = bounding_box_origin
    width, height = bounding_box_dimensions
    return AlignmentZone(
        left=int(origin_x - margins["left"]),
        top=int(origin_y - margins["top"]),
        right=int(origin_x + margins["right"] + width),
        bottom=int(origin_y + margins["bottom"] + height),
    )


def clip_alignment_zone(
    zone: AlignmentZone, *, image_width: int, image_height: int
) -> AlignmentZone:
    left = max(0, min(zone.left, image_width))
    right = max(0, min(zone.right, image_width))
    top = max(0, min(zone.top, image_height))
    bottom = max(0, min(zone.bottom, image_height))
    return AlignmentZone(left=left, top=top, right=right, bottom=bottom)


def extract_alignment_zone(image: MatLike, zone: AlignmentZone) -> MatLike:
    """Crop one image with the zone, clipped to the image bounds."""
    height, width = image.shape[:2]
    clipped = clip_alignment_zone(zone, image_width=width, image_height=height)
    if clipped.width <= 0 or clipped.height <= 0:
        msg = f"alignment zone is empty after clipping: {zone} in {width}x{height}"
        raise ValueError(msg)
    return crop_region(image, clipped.top, clipped.bottom, clipped.left, clipped.right)


def resolve_block_alignment_margins(
    field_block_alignment: Mapping[str, object],
    template_margins: Mapping[str, float],
) -> Mapping[str, float]:
    margins = field_block_alignment.get("margins", template_margins)
    if not isinstance(margins, Mapping):
        msg = f"alignment margins must be a mapping, got {type(margins)!r}"
        raise TypeError(msg)
    return margins


def resolve_block_max_displacement(
    field_block_alignment: Mapping[str, object],
    template_max_displacement: int,
) -> int:
    raw_max_displacement = field_block_alignment.get(
        "maxDisplacement", template_max_displacement
    )
    if isinstance(raw_max_displacement, bool) or not isinstance(
        raw_max_displacement, (int, float, str)
    ):
        msg = f"maxDisplacement must be numeric, got {type(raw_max_displacement)!r}"
        raise TypeError(msg)
    return int(raw_max_displacement)


def resolve_block_min_confidence(
    field_block_alignment: Mapping[str, object],
    template_alignment: Mapping[str, object],
    config_min_confidence: float,
) -> float:
    """fieldBlocks.*.alignment.minConfidence > alignment.minConfidence > config.

    Same override shape as emptyValue / maxDisplacement: nearer keys win.
    """
    if "minConfidence" in field_block_alignment:
        raw_min_confidence = field_block_alignment["minConfidence"]
    elif "minConfidence" in template_alignment:
        raw_min_confidence = template_alignment["minConfidence"]
    else:
        raw_min_confidence = config_min_confidence
    if isinstance(raw_min_confidence, bool) or not isinstance(
        raw_min_confidence, (int, float, str)
    ):
        msg = f"minConfidence must be numeric, got {type(raw_min_confidence)!r}"
        raise TypeError(msg)
    return float(raw_min_confidence)
