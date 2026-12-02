# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import ClassVar

import cv2
import numpy as np
from typing_extensions import override

from src.processors.constants import (
    DOT_LINE_LAYOUT_ZONE_PRESETS,
    DOT_ZONE_TYPES_IN_ORDER,
    EDGE_TYPES_IN_ORDER,
    LINE_ZONE_TYPES_IN_ORDER,
    TARGET_EDGE_FOR_LINE,
    EdgeType,
    ScannerType,
    SelectorType,
    WarpMethod,
    ZonePreset,
)
from src.processors.exceptions import SheetDetectionError
from src.processors.internal.CropOnPatchesCommon import CropOnPatchesCommon
from src.utils.debug_images import DebugLevel
from src.utils.drawing import DrawingUtils
from src.utils.exceptions import InputConfigurationError
from src.utils.image import ImageUtils
from src.utils.interaction import InteractionUtils
from src.utils.math import MathUtils


class CropOnDotLines(CropOnPatchesCommon):
    __is_internal_preprocessor__: ClassVar = True

    scan_zone_presets_for_layout: ClassVar = DOT_LINE_LAYOUT_ZONE_PRESETS

    default_scan_zone_descriptions: ClassVar = {
        **{
            zone_preset: {
                "scannerType": ScannerType.PATCH_DOT,
                "selector": "SELECT_CENTER",
                "maxPoints": 2,  # for cropping
            }
            for zone_preset in DOT_ZONE_TYPES_IN_ORDER
        },
        **{
            zone_preset: {
                "scannerType": ScannerType.PATCH_LINE,
                "selector": "LINE_OUTER_EDGE",
            }
            for zone_preset in LINE_ZONE_TYPES_IN_ORDER
        },
        "CUSTOM": {},
    }

    default_points_selector_map: ClassVar = {
        "CENTERS": {
            ZonePreset.topLeftDot: "SELECT_CENTER",
            ZonePreset.topRightDot: "SELECT_CENTER",
            ZonePreset.bottomRightDot: "SELECT_CENTER",
            ZonePreset.bottomLeftDot: "SELECT_CENTER",
            ZonePreset.leftLine: "LINE_OUTER_EDGE",
            ZonePreset.rightLine: "LINE_OUTER_EDGE",
        },
        "INNER_WIDTHS": {
            ZonePreset.topLeftDot: "SELECT_TOP_RIGHT",
            ZonePreset.topRightDot: "SELECT_TOP_LEFT",
            ZonePreset.bottomRightDot: "SELECT_BOTTOM_LEFT",
            ZonePreset.bottomLeftDot: "SELECT_BOTTOM_RIGHT",
            ZonePreset.leftLine: "LINE_INNER_EDGE",
            ZonePreset.rightLine: "LINE_INNER_EDGE",
        },
        "INNER_HEIGHTS": {
            ZonePreset.topLeftDot: "SELECT_BOTTOM_LEFT",
            ZonePreset.topRightDot: "SELECT_BOTTOM_RIGHT",
            ZonePreset.bottomRightDot: "SELECT_TOP_RIGHT",
            ZonePreset.bottomLeftDot: "SELECT_TOP_LEFT",
            ZonePreset.leftLine: "LINE_OUTER_EDGE",
            ZonePreset.rightLine: "LINE_OUTER_EDGE",
        },
        "INNER_CORNERS": {
            ZonePreset.topLeftDot: "SELECT_BOTTOM_RIGHT",
            ZonePreset.topRightDot: "SELECT_BOTTOM_LEFT",
            ZonePreset.bottomRightDot: "SELECT_TOP_LEFT",
            ZonePreset.bottomLeftDot: "SELECT_TOP_RIGHT",
            ZonePreset.leftLine: "LINE_INNER_EDGE",
            ZonePreset.rightLine: "LINE_INNER_EDGE",
        },
        "OUTER_CORNERS": {
            ZonePreset.topLeftDot: "SELECT_TOP_LEFT",
            ZonePreset.topRightDot: "SELECT_TOP_RIGHT",
            ZonePreset.bottomRightDot: "SELECT_BOTTOM_RIGHT",
            ZonePreset.bottomLeftDot: "SELECT_BOTTOM_LEFT",
            ZonePreset.leftLine: "LINE_OUTER_EDGE",
            ZonePreset.rightLine: "LINE_OUTER_EDGE",
        },
    }

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        tuning_options = self.tuning_options
        self.line_kernel_morph = cv2.getStructuringElement(
            cv2.MORPH_RECT, tuple(tuning_options.get("lineKernel", [2, 10]))
        )
        self.dot_kernel_morph = cv2.getStructuringElement(
            cv2.MORPH_RECT, tuple(tuning_options.get("dotKernel", [5, 5]))
        )

    @override
    def validate_scan_zones(self):
        # TODO: more validations here at child class level (customOptions etc)
        return super().validate_scan_zones()

    @override
    def validate_and_remap_options_schema(self, options):
        layout_type = options["type"]
        tuning_options = options.get("tuningOptions", {})
        parsed_options = {
            "defaultSelector": options.get("defaultSelector", "CENTERS"),
            "pointsLayout": layout_type,
            "enableCropping": options.get("enableCropping", True),  # temp
            "tuningOptions": {
                "warpMethod": tuning_options.get(
                    "warpMethod", WarpMethod.PERSPECTIVE_TRANSFORM
                )
            },
        }

        # TODO: add default values for provided options["scanZones"]? like get "maxPoints" from options["lineMaxPoints"]
        # inject scanZones
        parsed_options["scanZones"] = [
            # Note: currently at CropOnMarkers/CropOnDotLines level, 'scanZones' is extended provided zones
            *options.get("scanZones", []),
            *[
                {
                    "zonePreset": zone_preset,
                    "zoneDescription": options[zone_preset],
                    "customOptions": {
                        # TODO: get customOptions here
                    },
                }
                for zone_preset in self.scan_zone_presets_for_layout[layout_type]
                if zone_preset in options
            ],
        ]
        return parsed_options

    edge_selector_map: ClassVar = {
        ZonePreset.topLine: {
            "LINE_INNER_EDGE": EdgeType.BOTTOM,
            "LINE_OUTER_EDGE": EdgeType.TOP,
        },
        ZonePreset.leftLine: {
            "LINE_INNER_EDGE": EdgeType.RIGHT,
            "LINE_OUTER_EDGE": EdgeType.LEFT,
        },
        ZonePreset.bottomLine: {
            "LINE_INNER_EDGE": EdgeType.TOP,
            "LINE_OUTER_EDGE": EdgeType.BOTTOM,
        },
        ZonePreset.rightLine: {
            "LINE_INNER_EDGE": EdgeType.LEFT,
            "LINE_OUTER_EDGE": EdgeType.RIGHT,
        },
    }

    @staticmethod
    def select_edge_from_scan_zone(zone_description, edge_type):
        destination_rectangle = MathUtils.get_rectangle_points_from_box(
            zone_description["origin"], zone_description["dimensions"]
        )

        return MathUtils.select_edge_from_rectangle(destination_rectangle, edge_type)

    @override
    def find_and_select_points_from_line(
        self, image, zone_preset, zone_description, _file_path
    ):
        zone_label = zone_description["label"]
        points_selector = zone_description.get(
            "selector",
            self.default_points_selector.get(zone_label, SelectorType.LINE_OUTER_EDGE),
        )

        line_edge_contours_map = self.find_line_corners_and_contours(
            image, zone_description
        )

        selected_edge_type = self.edge_selector_map[zone_label][points_selector]
        target_edge_type = TARGET_EDGE_FOR_LINE[zone_preset]
        selected_contour = line_edge_contours_map[selected_edge_type]
        destination_line = self.select_edge_from_scan_zone(
            zone_description, selected_edge_type
        )
        # Ensure clockwise order after extraction
        if selected_edge_type != target_edge_type:
            selected_contour.reverse()
            destination_line.reverse()

        max_points = zone_description.get("maxPoints", None)

        # Extrapolates the destination_line to get approximate destination points
        (
            control_points,
            destination_points,
        ) = ImageUtils.get_control_destination_points_from_contour(
            selected_contour, destination_line, max_points
        )
        return control_points, destination_points, selected_contour

    def find_line_corners_and_contours(self, image, zone_description):
        zone_label = zone_description["label"]
        config = self.tuning_config
        tuning_options = self.tuning_options

        zone, zone_start, _ = self.compute_scan_zone_util(image, zone_description)

        line_blur_kernel = tuning_options.get("lineBlurKernel", None)
        if line_blur_kernel:
            zone_h, zone_w = zone.shape
            blur_h, blur_w = line_blur_kernel

            if not (zone_h > blur_h and zone_w > blur_w):
                msg = f"The zone '{zone_label}' is smaller than provided lineBlurKernel: {zone.shape} < {line_blur_kernel}"
                raise InputConfigurationError(msg)
            zone = cv2.GaussianBlur(zone, line_blur_kernel, 0)

        # Make boxes darker (less gamma)
        darker_image = ImageUtils.adjust_gamma(zone, config.thresholding.GAMMA_LOW)

        # Lines are expected to be fairly dark
        line_threshold = tuning_options.get("lineThreshold", 180)

        _, thresholded = cv2.threshold(
            darker_image, line_threshold, 255, cv2.THRESH_TRUNC
        )
        normalised = ImageUtils.normalize(thresholded)
        # add white padding
        kernel_height, kernel_width = self.line_kernel_morph.shape[:2]
        white, pad_range = ImageUtils.pad_image_from_center(
            normalised, kernel_width * 2, kernel_height * 2, 255
        )

        # Threshold-Normalize after morph + white padding
        _, white_thresholded = cv2.threshold(
            white, line_threshold, 255, cv2.THRESH_TRUNC
        )
        white_normalised = ImageUtils.normalize(white_thresholded)

        # Open : erode then dilate
        line_morphed = cv2.morphologyEx(
            white_normalised,
            cv2.MORPH_OPEN,
            self.line_kernel_morph,
            iterations=3,
        )

        # remove white padding
        line_morphed = line_morphed[
            pad_range[0] : pad_range[1], pad_range[2] : pad_range[3]
        ]

        self.debug_images.collect_images(
            DebugLevel.INTERMEDIATES,
            darker_image,
            normalised,
            white_thresholded,
            white_normalised,
            line_morphed,
        )
        if self.debug_images.show_image_level == DebugLevel.STEPS:
            InteractionUtils.show(
                f"morph_opened_{zone_label}", line_morphed, pause=False
            )

        (
            _,
            edge_contours_map,
        ) = self.find_corners_and_contours_map_using_canny(
            zone_start, line_morphed, zone_description
        )

        if edge_contours_map is None:
            msg = f"No line match found at origin: {zone_description['origin']} with dimensions: {zone_description['dimensions']}"
            raise SheetDetectionError(
                msg,
                stage="preprocess.CropOnDotLines",
                code="MARKER_LINE_NOT_FOUND",
                suggested_actions=[
                    "Set outputs.show_image_level to 4 to inspect line detection",
                    "Adjust the marker scanZone margins around the printed line",
                ],
                details={
                    "preprocessor": "CropOnDotLines",
                    "marker_zone": zone_label,
                },
            )
        return edge_contours_map

    @override
    def find_dot_corners_from_options(self, image, zone_description, _file_path):
        tuning_options = self.tuning_options
        zone_label = zone_description["label"]

        zone, zone_start, _ = self.compute_scan_zone_util(image, zone_description)
        # TODO: simple colored thresholding to clear out noise?

        dot_blur_kernel = tuning_options.get("dotBlurKernel", None)
        if dot_blur_kernel:
            zone_h, zone_w = zone.shape
            blur_h, blur_w = dot_blur_kernel

            if not (zone_h > blur_h and zone_w > blur_w):
                msg = f"The zone '{zone_label}' is smaller than provided dotBlurKernel: {zone.shape} < {dot_blur_kernel}"
                raise InputConfigurationError(msg)
            zone = cv2.GaussianBlur(zone, dot_blur_kernel, 0)

        # add white padding (to avoid dilations sticking to edges)
        kernel_height, kernel_width = self.dot_kernel_morph.shape[:2]
        white_padded_zone, pad_range = ImageUtils.pad_image_from_center(
            zone, kernel_width * 2, kernel_height * 2, 255
        )

        # Open : erode then dilate
        morphed_zone = cv2.morphologyEx(
            white_padded_zone, cv2.MORPH_OPEN, self.dot_kernel_morph, iterations=3
        )

        # TODO: try pyrDown to 64 values and find the outlier for black threshold?
        # Dots are expected to be fairly dark
        dot_threshold = tuning_options.get("dotThreshold", 150)

        # Threshold-Normalize after morph + white padding
        _, white_thresholded = cv2.threshold(
            morphed_zone, dot_threshold, 255, cv2.THRESH_TRUNC
        )
        white_normalised = ImageUtils.normalize(white_thresholded)

        # TODO: check if thresholding before morph gives better results (similar to line)

        # remove white padding
        white_normalised = white_normalised[
            pad_range[0] : pad_range[1], pad_range[2] : pad_range[3]
        ]

        self.debug_images.collect_images(
            DebugLevel.INTERMEDIATES,
            zone,
            morphed_zone,
            white_thresholded,
            white_normalised,
        )
        self.debug_images.show_image(
            DebugLevel.STEPS,
            f"{zone_label}: threshold_normalised",
            white_normalised,
            pause=False,
        )

        corners, _ = self.find_corners_and_contours_map_using_canny(
            zone_start, white_normalised, zone_description
        )
        if corners is None:
            self.debug_images.show_collected(
                DebugLevel.RESULTS, "No patch/dot debug hstack", pause=0
            )
            self.debug_images.show_stack(
                DebugLevel.RESULTS,
                f"No patch/dot found for {zone_label}",
                [self.debug_image, zone, white_thresholded],
                pause=1,
            )

            msg = f"No patch/dot found at origin: {zone_description['origin']} with dimensions: {zone_description['dimensions']}"
            raise SheetDetectionError(
                msg,
                stage="preprocess.CropOnDotLines",
                code="MARKER_DOT_NOT_FOUND",
                suggested_actions=[
                    "Set outputs.show_image_level to 4 to inspect dot detection",
                    "Adjust the marker scanZone margins or dotThreshold",
                ],
                details={
                    "preprocessor": "CropOnDotLines",
                    "marker_zone": zone_label,
                },
            )

        return corners

    # TODO: >> create a Scanzone class and move some methods there
    # TODO: add support for more methods for finding corners (like hough lines, convex hull, etc)
    def find_corners_and_contours_map_using_canny(
        self, zone_start, zone, zone_description
    ):
        scanner_type, zone_label = (
            zone_description["scannerType"],
            zone_description["label"],
        )
        config = self.tuning_config
        canny_edges = cv2.Canny(zone, 185, 55)
        self.debug_images.collect_images(DebugLevel.INTERMEDIATES, canny_edges)

        # Should mostly return a single contour in the zone
        all_contours = ImageUtils.extract_contours(
            cv2.findContours(
                canny_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )  # cv2.CHAIN_APPROX_NONE)
        )
        # Note: skipping convexHull here because we want to preserve the curves

        if len(all_contours) == 0:
            return None, None

        ordered_patch_corners, edge_contours_map = None, None
        sorted_contours_by_area = sorted(
            all_contours, key=cv2.contourArea, reverse=True
        )
        largest_contour = sorted_contours_by_area[0]

        if self.debug_images.is_enabled(DebugLevel.INTERMEDIATES):
            h, w = canny_edges.shape[:2]
            contour_overlay = 255 * np.ones((h, w), np.uint8)
            DrawingUtils.draw_contour(contour_overlay, largest_contour)
            self.debug_images.collect_images(DebugLevel.INTERMEDIATES, contour_overlay)

        # Convert to list of 2d points
        bounding_contour = np.vstack(largest_contour).squeeze()

        # TODO: see if bounding_hull is still needed
        bounding_hull = cv2.convexHull(bounding_contour)

        if scanner_type == ScannerType.PATCH_DOT:
            # Bounding rectangle will not be rotated
            x, y, w, h = cv2.boundingRect(bounding_hull)
            patch_corners = MathUtils.get_rectangle_points(x, y, w, h)
            (
                ordered_patch_corners,
                edge_contours_map,
            ) = ImageUtils.split_patch_contour_on_corners(
                patch_corners, bounding_contour
            )
        elif scanner_type == ScannerType.PATCH_LINE:
            # Rotated rectangle can correct slight rotations better
            rotated_rect = cv2.minAreaRect(bounding_hull)
            # TODO: less confidence if angle = rotated_rect[2] is too skew
            rotated_rect_points = cv2.boxPoints(rotated_rect)
            patch_corners = np.intp(rotated_rect_points)
            (
                ordered_patch_corners,
                edge_contours_map,
            ) = ImageUtils.split_patch_contour_on_corners(
                patch_corners, bounding_contour
            )
        else:
            msg = f"Unsupported scanner type: {scanner_type}"
            raise ValueError(msg)

        # TODO: less confidence if given dimensions differ from matched block size (also give a warning)
        debug_images = self.debug_images
        if (
            debug_images.is_enabled(DebugLevel.INTERMEDIATES)
            and ordered_patch_corners is not None
        ):
            corners_contour_overlay = canny_edges.copy()
            DrawingUtils.draw_contour(corners_contour_overlay, ordered_patch_corners)
            debug_images.collect_images(
                DebugLevel.INTERMEDIATES, corners_contour_overlay
            )
        debug_images.show_collected(
            DebugLevel.INTERMEDIATES,
            f"Debug Largest Patch: {zone_label}",
            pause=0,
            resize_to_height=True,
            config=config,
        )
        debug_images.clear_collected()

        absolute_corners = MathUtils.shift_points_from_origin(
            zone_start, ordered_patch_corners
        )

        shifted_edge_contours_map = {
            edge_type: MathUtils.shift_points_from_origin(
                zone_start, edge_contours_map[edge_type]
            )
            for edge_type in EDGE_TYPES_IN_ORDER
        }

        return absolute_corners, shifted_edge_contours_map
