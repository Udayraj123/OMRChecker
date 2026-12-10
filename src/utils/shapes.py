# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_scan_zone_corners,
)
from src.utils.corner_geometry import corners_to_lists
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger


class ShapeUtils:
    @staticmethod
    def compute_scan_zone_rectangle(zone_description, include_margins):
        origin_x, origin_y = zone_description["origin"]
        width, height = zone_description["dimensions"]
        left = right = top = bottom = 0
        if include_margins:
            margins = zone_description["margins"]
            left, right = margins["left"], margins["right"]
            top, bottom = margins["top"], margins["bottom"]
        return corners_to_lists(
            compute_scan_zone_corners(
                LayoutPoint(origin_x, origin_y),
                width,
                height,
                left,
                right,
                top,
                bottom,
                include_margins,
            )
        )

    @staticmethod
    def extract_image_from_zone_description(image, zone_description):
        # TODO: check bug in margins for scan zone
        zone_label = zone_description["label"]
        scan_zone_rectangle = ShapeUtils.compute_scan_zone_rectangle(
            zone_description, include_margins=True
        )
        return (
            ShapeUtils.extract_image_from_zone_rectangle_strict(
                image, zone_label, scan_zone_rectangle
            ),
            scan_zone_rectangle,
        )

    @staticmethod
    def extract_image_from_zone_rectangle_strict(
        image, zone_label, scan_zone_rectangle
    ):
        # parse arguments
        h, w = image.shape[:2]
        # compute zone and clip to image dimensions
        zone_start = list(map(int, scan_zone_rectangle[0]))
        zone_end = list(map(int, scan_zone_rectangle[2]))

        if zone_start[0] < 0 or zone_start[1] < 0 or zone_end[0] > w or zone_end[1] > h:
            msg = f"Zone '{zone_label}' with scan rectangle: {[zone_start, zone_end]} overflows the image boundary {[w, h]}."
            raise InputConfigurationError(msg)

        # Extract image zone
        return ShapeUtils.extract_image_from_zone_rectangle(
            image, zone_label, scan_zone_rectangle
        )

    @staticmethod
    def extract_image_from_zone_rectangle(image, zone_label, scan_zone_rectangle):
        # parse arguments
        h, w = image.shape[:2]
        # compute zone and clip to image dimensions
        zone_start = list(map(int, scan_zone_rectangle[0]))
        zone_end = list(map(int, scan_zone_rectangle[2]))

        if zone_start[0] < 0 or zone_start[1] < 0 or zone_end[0] > w or zone_end[1] > h:
            logger.warning(
                f"Clipping label {zone_label} with scan rectangle: {[zone_start, zone_end]} to image boundary {[w, h]}."
            )
            # TODO: zone_start, zone_end = ImageUtils.clip_zone_to_image_bounds([zone_start, zone_end], image)
            zone_start = [max(0, zone_start[0]), max(0, zone_start[1])]
            zone_end = [min(w, zone_end[0]), min(h, zone_end[1])]

        # Extract image zone
        return image[zone_start[1] : zone_end[1], zone_start[0] : zone_end[0]]
