# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Image based feature alignment.

Credits: https://www.learnopencv.com/image-alignment-feature-based-using-opencv-c-python/.
"""

from typing import TYPE_CHECKING, override

import cv2
import numpy as np

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)
from src.utils.debug_images import DebugLevel
from src.utils.image import ImageUtils
from src.utils.interaction import InteractionUtils
from src.utils.runtime_profile import require_capability

if TYPE_CHECKING:
    from pathlib import Path

# TODO: support WarpOnPointsCommon?


class FeatureBasedAlignment(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "FeatureBasedAlignment"

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        require_capability(
            "supports_feature_based_alignment",
            feature="FeatureBasedAlignment preprocessor",
        )
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        options = self.options

        # process reference image
        self.reference_path = self.get_relative_path(options["reference"])
        reference_image = ImageUtils.read_grayscale_reference(
            self.reference_path, "Reference image for FeatureBasedAlignment"
        )
        self.reference_image = ImageUtils.resize_to_shape(
            self.processing_image_shape, reference_image
        )
        # get options with defaults
        self.max_features = int(options.get("maxFeatures", 500))
        self.good_match_percent = options.get("goodMatchPercent", 0.10)

        matcher_type = options.get("matcherType", "BRUTEFORCE_HAMMING")
        if matcher_type == "NORM_HAMMING":
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        elif matcher_type == "BRUTEFORCE_HAMMING":
            self.matcher = cv2.DescriptorMatcher.create(
                cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING
            )

        self.use_affine_transform = options.get("2d", True)
        # Extract keypoints and description of source image
        self.orb = cv2.ORB.create(self.max_features)
        self.reference_keypoints, self.reference_descriptors = (
            self.orb.detectAndCompute(
                self.reference_image,
                None,
            )
        )

    @override
    def __str__(self) -> str:
        return self.reference_path.name

    @override
    def exclude_files(self) -> list[Path]:
        return [self.reference_path]

    @override
    def apply_filter(self, image, colored_image, _template, _file_path):
        config = self.tuning_config
        image = cv2.normalize(image, None, 0, 255, norm_type=cv2.NORM_MINMAX)

        # Detect Oriented Fast and Rotated Brief (ORB) features and compute descriptors.
        input_keypoints, input_descriptors = self.orb.detectAndCompute(image, None)

        # Match features.

        matches = np.array(
            self.matcher.match(input_descriptors, self.reference_descriptors, None)
        )

        # Sort matches by score
        matches = sorted(matches, key=lambda match: match.distance, reverse=False)

        # Note: we can also enhance the algorithm to discard matches after the first "large jump" if present

        # Remove not so good matches
        num_good_matches = int(len(matches) * self.good_match_percent)
        matches = matches[:num_good_matches]

        # Draw top matches
        if self.debug_images.is_enabled(DebugLevel.MATCHES):
            matches_preview = cv2.drawMatches(
                image,
                input_keypoints,
                self.reference_image,
                self.reference_keypoints,
                matches,
                None,
            )
            matches_preview = ImageUtils.resize_single(
                matches_preview, u_height=config.outputs.display_image_dimensions[1]
            )
            InteractionUtils.show(
                "Alignment Matches",
                matches_preview,
                resize_to_height=True,
                config=config,
            )

        # Extract location of good matches
        input_match_points = np.zeros((len(matches), 2), dtype=np.float32)
        reference_match_points = np.zeros((len(matches), 2), dtype=np.float32)

        for i, match in enumerate(matches):
            input_match_points[i, :] = input_keypoints[match.queryIdx].pt
            reference_match_points[i, :] = self.reference_keypoints[match.trainIdx].pt

        # Find homography
        height, width = self.reference_image.shape[:2]
        if self.use_affine_transform:
            # Note: estimateAffinePartial2D might save on computation as we expect no noise in the data
            affine_matrix, _inliers = cv2.estimateAffine2D(
                input_match_points, reference_match_points
            )
            # 2D == in image plane:

            warped_image = cv2.warpAffine(image, affine_matrix, (width, height))

            if config.outputs.colored_outputs_enabled:
                colored_image = cv2.warpAffine(
                    colored_image, affine_matrix, (width, height)
                )
        else:
            # Use homography
            homography_matrix, _mask = cv2.findHomography(
                input_match_points, reference_match_points, cv2.RANSAC
            )
            # 3D == perspective from out of plane:
            warped_image = cv2.warpPerspective(
                image, homography_matrix, (width, height)
            )

            if config.outputs.colored_outputs_enabled:
                colored_image = cv2.warpPerspective(
                    colored_image, homography_matrix, (width, height)
                )

        return warped_image, colored_image, _template
