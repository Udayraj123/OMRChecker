# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure FOUR_MARKERS crop: marker zones, marker preparation, matching and perspective warp.

CropOnCustomMarkers runs this for production and the TS port generates the same code. Only
plain numbers, lists and dataclasses are used here; slices and indices go through helpers.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike  # noqa: TC002

from src.algorithm.template.layout.layout_geometry import (
    CornerQuad,
    LayoutPoint,
    ZoneMargins,
    compute_center_point,
    compute_quadrant_bounds,
    compute_quadrant_margins,
    compute_quadrant_origin,
    compute_scan_zone_corners,
)
from src.processors.custom_markers import best_marker_match
from src.utils.checked_access import crop_region
from src.utils.corner_geometry import (
    compute_warp_box_dimensions,
    compute_warp_destination_points,
    corners_to_lists,
    order_corners,
    shift_corners,
)


@dataclass(frozen=True)
class ZoneBox:
    origin: LayoutPoint
    width: float
    height: float
    margins: ZoneMargins


@dataclass(frozen=True)
class MarkerZone:
    zone: ZoneBox
    marker: MatLike
    selector: str


@dataclass(frozen=True)
class MarkerSearch:
    rescale_low: float
    rescale_high: float
    steps: int
    min_score: float
    apply_erode_subtract: bool


def quadrant_zone(
    quadrant: str, height: int, width: int, marker_width: int, marker_height: int
) -> ZoneBox:
    bounds = compute_quadrant_bounds(quadrant, height, width)
    origin = compute_quadrant_origin(bounds, marker_width, marker_height)
    margins = compute_quadrant_margins(bounds, marker_width, marker_height)
    return ZoneBox(
        origin,
        marker_width,
        marker_height,
        ZoneMargins(
            margins.horizontal, margins.horizontal, margins.vertical, margins.vertical
        ),
    )


def zone_rectangle(zone: ZoneBox, include_margins: bool) -> CornerQuad:  # noqa: FBT001
    margins = zone.margins
    return compute_scan_zone_corners(
        zone.origin,
        zone.width,
        zone.height,
        margins.left,
        margins.right,
        margins.top,
        margins.bottom,
        include_margins,
    )


def crop_box(image: MatLike, left: int, top: int, right: int, bottom: int) -> MatLike:
    return crop_region(image, top, bottom, left, right)


def crop_zone(image: MatLike, rectangle: CornerQuad) -> MatLike:
    """Patch under a zone, with the bounds truncated and clipped to the image."""
    left = max(0, int(rectangle.top_left.x))
    top = max(0, int(rectangle.top_left.y))
    right = min(image.shape[1], int(rectangle.bottom_right.x))
    bottom = min(image.shape[0], int(rectangle.bottom_right.y))
    return crop_box(image, left, top, right, bottom)


def erode_by_five(image: MatLike) -> MatLike:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, [5, 5])
    return cv2.erode(image, kernel, None, [-1, -1], 5)


def normalize_marker(image: MatLike) -> MatLike:
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


def normalize_scan(image: MatLike) -> MatLike:
    """ImageUtils.normalize: a flat image is returned unchanged."""
    low, high, _low_location, _high_location = cv2.minMaxLoc(image)
    if low == high:
        return image
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)


def prepare_scan_image(image: MatLike, apply_erode_subtract: bool) -> MatLike:  # noqa: FBT001
    if apply_erode_subtract:
        return normalize_scan(image)
    return normalize_scan(cv2.subtract(image, erode_by_five(image)))


def default_reference_zone(height: int, width: int) -> ZoneBox:
    """The whole reference image, inset by one pixel, when no referenceZone is given."""
    return ZoneBox(LayoutPoint(1, 1), width - 1, height - 1, ZoneMargins(0, 0, 0, 0))


def prepare_marker(  # noqa: PLR0913
    reference: MatLike,
    reference_zone: ZoneBox,
    marker_width: int,
    marker_height: int,
    blur_kernel: list[int],
    apply_erode_subtract: bool,  # noqa: FBT001
) -> MatLike:
    origin = reference_zone.origin
    left = int(origin.x)
    top = int(origin.y)
    marker = crop_box(
        reference,
        left,
        top,
        int(origin.x + reference_zone.width),
        int(origin.y + reference_zone.height),
    )
    marker = cv2.resize(marker, [marker_width, marker_height])
    marker = cv2.GaussianBlur(marker, blur_kernel, 0)
    marker = normalize_marker(marker)
    return subtract_eroded(marker, apply_erode_subtract)


def subtract_eroded(image: MatLike, apply_erode_subtract: bool) -> MatLike:  # noqa: FBT001
    if apply_erode_subtract:
        return cv2.subtract(image, erode_by_five(image))
    return image


def default_marker_zones(  # noqa: PLR0913
    image: MatLike,
    top_left: MatLike,
    top_right: MatLike,
    bottom_right: MatLike,
    bottom_left: MatLike,
    default_selector: str,
) -> list[MarkerZone]:
    """Quadrant zones for the four markers, in order (top-left, top-right, bottom-right, bottom-left)."""
    return [
        marker_zone_in_quadrant(image, "topLeftMarker", top_left, default_selector),
        marker_zone_in_quadrant(image, "topRightMarker", top_right, default_selector),
        marker_zone_in_quadrant(
            image, "bottomRightMarker", bottom_right, default_selector
        ),
        marker_zone_in_quadrant(
            image, "bottomLeftMarker", bottom_left, default_selector
        ),
    ]


def marker_zone_in_quadrant(
    image: MatLike, quadrant: str, marker: MatLike, default_selector: str
) -> MarkerZone:
    zone = quadrant_zone(
        quadrant,
        image.shape[0],
        image.shape[1],
        marker.shape[1],
        marker.shape[0],
    )
    return MarkerZone(zone, marker, selector_for_zone(default_selector, quadrant))


def selector_for_zone(default_selector: str, zone_preset: str) -> str:
    """The corner of each marker's box that is used as a control point."""
    if default_selector == "CENTERS":
        return "SELECT_CENTER"
    if default_selector == "INNER_WIDTHS":
        return inner_widths_selector(zone_preset)
    if default_selector == "INNER_HEIGHTS":
        return inner_heights_selector(zone_preset)
    if default_selector == "INNER_CORNERS":
        return inner_corners_selector(zone_preset)
    return outer_corners_selector(zone_preset)


def inner_widths_selector(zone_preset: str) -> str:
    if zone_preset == "topLeftMarker":
        return "SELECT_TOP_RIGHT"
    if zone_preset == "topRightMarker":
        return "SELECT_TOP_LEFT"
    if zone_preset == "bottomRightMarker":
        return "SELECT_BOTTOM_LEFT"
    return "SELECT_BOTTOM_RIGHT"


def inner_heights_selector(zone_preset: str) -> str:
    if zone_preset == "topLeftMarker":
        return "SELECT_BOTTOM_LEFT"
    if zone_preset == "topRightMarker":
        return "SELECT_BOTTOM_RIGHT"
    if zone_preset == "bottomRightMarker":
        return "SELECT_TOP_RIGHT"
    return "SELECT_TOP_LEFT"


def inner_corners_selector(zone_preset: str) -> str:
    if zone_preset == "topLeftMarker":
        return "SELECT_BOTTOM_RIGHT"
    if zone_preset == "topRightMarker":
        return "SELECT_BOTTOM_LEFT"
    if zone_preset == "bottomRightMarker":
        return "SELECT_TOP_LEFT"
    return "SELECT_TOP_RIGHT"


def outer_corners_selector(zone_preset: str) -> str:
    if zone_preset == "topLeftMarker":
        return "SELECT_TOP_LEFT"
    if zone_preset == "topRightMarker":
        return "SELECT_TOP_RIGHT"
    if zone_preset == "bottomRightMarker":
        return "SELECT_BOTTOM_RIGHT"
    return "SELECT_BOTTOM_LEFT"


def select_point(rectangle: CornerQuad, selector: str) -> LayoutPoint:
    if selector == "SELECT_TOP_LEFT":
        return rectangle.top_left
    if selector == "SELECT_TOP_RIGHT":
        return rectangle.top_right
    if selector == "SELECT_BOTTOM_RIGHT":
        return rectangle.bottom_right
    if selector == "SELECT_BOTTOM_LEFT":
        return rectangle.bottom_left
    return compute_center_point(rectangle.top_left, rectangle.bottom_right)


def locate_marker(
    image: MatLike, marker_zone: MarkerZone, search: MarkerSearch
) -> CornerQuad | None:
    """Corners of the best marker match in the zone, or None below min_score."""
    rectangle = zone_rectangle(marker_zone.zone, True)  # noqa: FBT003
    patch = crop_zone(image, rectangle)
    match = best_marker_match(
        patch, marker_zone.marker, search.rescale_low, search.rescale_high, search.steps
    )
    if match is None or match.score < search.min_score:
        return None
    found = compute_scan_zone_corners(
        LayoutPoint(match.x, match.y),
        match.width,
        match.height,
        0,
        0,
        0,
        0,
        False,  # noqa: FBT003
    )
    return shift_corners(found, rectangle.top_left)


def warp_to_page(image: MatLike, control_points: list[LayoutPoint]) -> MatLike:
    """Perspective warp of the page from four control points, as WarpOnPointsCommon does."""
    ordered = order_corners(control_points)
    dimensions = compute_warp_box_dimensions(ordered)
    destination = compute_warp_destination_points(ordered)
    transform = cv2.getPerspectiveTransform(
        np.array(corners_to_lists(ordered), np.float32),
        np.array(corners_to_lists(destination), np.float32),
    )
    return cv2.warpPerspective(
        image,
        transform,
        [int(dimensions.x), int(dimensions.y)],
        None,
        cv2.INTER_LINEAR,
    )


def crop_on_four_markers(
    image: MatLike, marker_zones: list[MarkerZone], search: MarkerSearch
) -> MatLike | None:
    """Warped page from the four marker zones, or None when any marker is not found."""
    prepared = prepare_scan_image(image, search.apply_erode_subtract)
    control_points: list[LayoutPoint] = []
    for marker_zone in marker_zones:
        corners = locate_marker(prepared, marker_zone, search)
        if corners is None:
            return None
        control_points.append(select_point(corners, marker_zone.selector))
    return warp_to_page(prepared, control_points)
