# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Line-marker morphology for CropOnDotLines: darken, threshold, pad, open, unpad."""

from dataclasses import dataclass

import cv2
from cv2.typing import MatLike  # noqa: TC002

from src.utils.checked_access import crop_region
from src.utils.image_ops import (
    adjust_gamma,
    normalize_image,
    pad_image_from_center,
    pad_range_from_center,
)


@dataclass(frozen=True)
class LineMorphSteps:
    darker_image: MatLike
    normalised: MatLike
    white_thresholded: MatLike
    white_normalised: MatLike
    line_morphed: MatLike


def morph_line_zone(
    zone: MatLike,
    gamma_low: float,
    line_threshold: int,
    line_kernel: MatLike,
) -> LineMorphSteps:
    # Make boxes darker (less gamma)
    darker_image = adjust_gamma(zone, gamma_low)

    # Lines are expected to be fairly dark
    _ret_trunc, thresholded = cv2.threshold(
        darker_image, line_threshold, 255, cv2.THRESH_TRUNC
    )
    normalised = normalize_image(thresholded, 0, 255, cv2.NORM_MINMAX)

    # add white padding
    kernel_height = line_kernel.shape[0]
    kernel_width = line_kernel.shape[1]
    white_padded_zone = pad_image_from_center(
        normalised, kernel_width * 2, kernel_height * 2, 255
    )
    pad_range = pad_range_from_center(
        normalised.shape[0], normalised.shape[1], kernel_width * 2, kernel_height * 2
    )

    # Threshold-Normalize after morph + white padding
    _ret_white, white_thresholded = cv2.threshold(
        white_padded_zone, line_threshold, 255, cv2.THRESH_TRUNC
    )
    white_normalised = normalize_image(white_thresholded, 0, 255, cv2.NORM_MINMAX)

    # Open : erode then dilate
    # None dst and None anchor are cv2's defaults (anchor (-1, -1), the kernel centre).
    line_morphed = cv2.morphologyEx(  # pyright: ignore[reportCallIssue]
        white_normalised,
        cv2.MORPH_OPEN,
        line_kernel,
        None,
        None,  # pyright: ignore[reportArgumentType]
        3,
    )

    # remove white padding
    line_morphed = crop_region(
        line_morphed, pad_range.top, pad_range.bottom, pad_range.left, pad_range.right
    )

    return LineMorphSteps(
        darker_image, normalised, white_thresholded, white_normalised, line_morphed
    )
