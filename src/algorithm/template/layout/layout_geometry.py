# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Coordinates of fields, bubbles and bounding boxes. Pure, so the TS port transpiles it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayoutPoint:
    x: float
    y: float


@dataclass(frozen=True)
class CornerQuad:
    """Four corners in the order (top-left, top-right, bottom-right, bottom-left)."""

    top_left: LayoutPoint
    top_right: LayoutPoint
    bottom_right: LayoutPoint
    bottom_left: LayoutPoint


@dataclass(frozen=True)
class QuadrantBounds:
    start: LayoutPoint
    end: LayoutPoint


@dataclass(frozen=True)
class ZoneMargins:
    left: float
    right: float
    top: float
    bottom: float


@dataclass(frozen=True)
class QuadrantMargins:
    horizontal: float
    vertical: float


def compute_field_origins(
    origin: LayoutPoint, direction: str, labels_gap: float, count: int
) -> list[LayoutPoint]:
    step_x = labels_gap if direction == "vertical" else 0
    step_y = 0 if direction == "vertical" else labels_gap
    lead = LayoutPoint(origin.x, origin.y)
    origins: list[LayoutPoint] = []
    for _ in range(count):
        origins.append(lead)
        lead = LayoutPoint(lead.x + step_x, lead.y + step_y)
    return origins


def compute_bubble_origins(
    origin: LayoutPoint, direction: str, bubbles_gap: float, count: int
) -> list[LayoutPoint]:
    step_x = 0 if direction == "vertical" else bubbles_gap
    step_y = bubbles_gap if direction == "vertical" else 0
    bubble_point = origin
    origins: list[LayoutPoint] = []
    for _ in range(count):
        origins.append(bubble_point)
        bubble_point = LayoutPoint(bubble_point.x + step_x, bubble_point.y + step_y)
    return origins


def compute_bounding_box_origin(origins: list[LayoutPoint]) -> LayoutPoint:
    return LayoutPoint(
        min([origin.x for origin in origins]), min([origin.y for origin in origins])
    )


def compute_bounding_box_extent(
    origins: list[LayoutPoint], far_corners: list[LayoutPoint]
) -> LayoutPoint:
    box_origin = compute_bounding_box_origin(origins)
    return LayoutPoint(
        max([corner.x for corner in far_corners]) - box_origin.x,
        max([corner.y for corner in far_corners]) - box_origin.y,
    )


def compute_scan_box_origin(origin: LayoutPoint) -> LayoutPoint:
    return LayoutPoint(round(origin.x), round(origin.y))


def compute_shifted_position(position: LayoutPoint, shift: LayoutPoint) -> LayoutPoint:
    return LayoutPoint(position.x + shift.x, position.y + shift.y)


def compute_quadrant_bounds(quadrant: str, height: int, width: int) -> QuadrantBounds:
    """Corners of the quadrant that holds a marker."""
    half_height = height // 2
    half_width = width // 2
    if quadrant == "topLeftMarker":
        return QuadrantBounds(LayoutPoint(1, 1), LayoutPoint(half_width, half_height))
    if quadrant == "topRightMarker":
        return QuadrantBounds(
            LayoutPoint(half_width, 1), LayoutPoint(width, half_height)
        )
    if quadrant == "bottomRightMarker":
        return QuadrantBounds(
            LayoutPoint(half_width, half_height), LayoutPoint(width, height)
        )
    if quadrant == "bottomLeftMarker":
        return QuadrantBounds(
            LayoutPoint(1, half_height), LayoutPoint(half_width, height)
        )
    msg = f"Unexpected quadrant patch_type {quadrant}"
    raise ValueError(msg)


def compute_quadrant_origin(
    bounds: QuadrantBounds, marker_width: float, marker_height: float
) -> LayoutPoint:
    return LayoutPoint(
        (bounds.start.x + bounds.end.x - marker_width) // 2,
        (bounds.start.y + bounds.end.y - marker_height) // 2,
    )


def compute_quadrant_margins(
    bounds: QuadrantBounds, marker_width: float, marker_height: float
) -> QuadrantMargins:
    """Margins around a marker placed in the middle of its quadrant."""
    return QuadrantMargins(
        (bounds.end.x - bounds.start.x - marker_width) / 2 - 1,
        (bounds.end.y - bounds.start.y - marker_height) / 2 - 1,
    )


def compute_scan_zone_corners(  # noqa: PLR0913
    origin: LayoutPoint,
    width: float,
    height: float,
    left: float,
    right: float,
    top: float,
    bottom: float,
    include_margins: bool,  # noqa: FBT001
) -> CornerQuad:
    """Corners of the zone, grown by the margins when requested."""
    grow_left = left if include_margins else 0
    grow_right = right if include_margins else 0
    grow_top = top if include_margins else 0
    grow_bottom = bottom if include_margins else 0
    x = origin.x - grow_left
    y = origin.y - grow_top
    w = width + grow_left + grow_right
    h = height + grow_top + grow_bottom
    return CornerQuad(
        LayoutPoint(x, y),
        LayoutPoint(x + w, y),
        LayoutPoint(x + w, y + h),
        LayoutPoint(x, y + h),
    )


def compute_center_point(
    top_left: LayoutPoint, bottom_right: LayoutPoint
) -> LayoutPoint:
    return LayoutPoint(
        (top_left.x + bottom_right.x) // 2,
        (top_left.y + bottom_right.y) // 2,
    )


def compute_marker_scales(
    rescale_lo: float, rescale_hi: float, steps: int
) -> list[float]:
    """Scales from the top of the range downwards, as np.arange(hi, lo, -descent) / 100."""
    descent = (rescale_hi - rescale_lo) // steps
    # Count of np.arange(hi, lo, -descent): ceil((hi - lo) / descent) without math.ceil.
    count = -((rescale_lo - rescale_hi) // descent)
    scales: list[float] = []
    index = 0
    while index < count:
        scale = (rescale_hi - index * descent) * 1 / 100
        if scale > 0.0:
            scales.append(scale)
        index += 1
    return scales
