# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.utils.debug_images import DebugLevel
from src.utils.interaction import InteractionUtils
from src.utils.logger import logger
from src.utils.math import MathUtils

if TYPE_CHECKING:
    from cv2.typing import IndexParams, SearchParams

MIN_MATCH_COUNT = 10
FLANN_INDEX_KDTREE = 0


FLANN_INDEX_PARAMS: IndexParams = {"algorithm": FLANN_INDEX_KDTREE, "trees": 5}
FLANN_SEARCH_PARAMS: SearchParams = {"checks": 50}


class SiftMatcher:
    sift = cv2.SIFT.create()
    # TODO: [later] add support for more matchers
    flann = cv2.FlannBasedMatcher(FLANN_INDEX_PARAMS, FLANN_SEARCH_PARAMS)

    @staticmethod
    def get_matches(
        field_block_name, gray_image, alignment_image, max_displacement, config
    ):
        cv2.setRNGSeed(0)

        # find the keypoints and descriptors with SIFT
        source_features, source_descriptors = SiftMatcher.sift.detectAndCompute(
            alignment_image, None
        )
        destination_features, destination_descriptors = (
            SiftMatcher.sift.detectAndCompute(gray_image, None)
        )

        logger.debug(
            f"SIFT: {field_block_name}: alignment_image.shape", alignment_image.shape
        )
        logger.debug(f"SIFT: {field_block_name}: gray_image.shape", gray_image.shape)
        logger.debug(
            f"SIFT: {field_block_name}: alignment_image", np.histogram(alignment_image)
        )
        logger.debug(f"SIFT: {field_block_name}: gray_image", np.histogram(gray_image))
        if source_descriptors is None or destination_descriptors is None:
            return []
        matches = SiftMatcher.flann.knnMatch(
            source_descriptors, destination_descriptors, k=2
        )

        # store all the good matches as per Lowe's ratio test.
        good_matches = []
        matched_point_pairs = []

        for pair in matches:
            if len(pair) < 2:
                continue
            best_match, second_best_match = pair
            # TODO: fix the max displacement filter for a more general case
            source_feature_point, destination_feature_point = (
                source_features[best_match.queryIdx].pt,
                destination_features[best_match.trainIdx].pt,
            )

            if (
                best_match.distance < second_best_match.distance
                and MathUtils.distance(source_feature_point, destination_feature_point)
                <= max_displacement
            ):
                good_matches.append(best_match)
                # the "destination" matches from sift are actually "source" for warping because we want to reverse the matching positions onto the alignment image
                matched_point_pairs.append(
                    [destination_feature_point, source_feature_point]
                )

        ordered = sorted(
            zip(good_matches, matched_point_pairs, strict=True),
            key=lambda match_with_pair: (
                match_with_pair[0].distance,
                match_with_pair[0].queryIdx,
                match_with_pair[0].trainIdx,
            ),
        )
        good_matches = [match_with_pair[0] for match_with_pair in ordered]
        matched_point_pairs = [match_with_pair[1] for match_with_pair in ordered]

        if len(good_matches) > MIN_MATCH_COUNT:
            # store all if len(good_matches)>MIN_MATCH_COUNT:
            source_points = np.array(
                [source_features[match.queryIdx].pt for match in good_matches],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            destination_points = np.array(
                [destination_features[match.trainIdx].pt for match in good_matches],
                dtype=np.float32,
            ).reshape(-1, 1, 2)

            logger.debug(f"SIFT: {field_block_name}: source points", source_points)
            logger.debug(
                f"SIFT: {field_block_name}: destination points", destination_points
            )

            # TODO: understand inlier_flags and need of homography for SIFT
            homography_matrix, inlier_mask = cv2.findHomography(
                source_points, destination_points, cv2.RANSAC, max_displacement
            )
            inlier_flags = inlier_mask.ravel().tolist()

            height, width = alignment_image.shape
            page_corners = np.array(
                [[0, 0], [0, height - 1], [width - 1, height - 1], [width - 1, 0]],
                dtype=np.float32,
            ).reshape(-1, 1, 2)
            warped_page_corners = cv2.perspectiveTransform(
                page_corners, homography_matrix
            )
            logger.debug(
                f"SIFT: {field_block_name}: homography dst points", warped_page_corners
            )

        else:
            logger.critical(
                f"Not enough matches are found - {len(good_matches)}/{MIN_MATCH_COUNT}"
            )
            inlier_flags = None
            warped_page_corners = None

        if config.outputs.show_image_level >= DebugLevel.ALL:
            # Crop is a view of the page — never draw on gray_image in place.
            display_gray = gray_image.copy()
            if warped_page_corners is not None:
                cv2.polylines(
                    display_gray,
                    [warped_page_corners.astype(np.int32)],
                    True,  # noqa: FBT003
                    155,
                    3,
                    cv2.LINE_AA,
                )
            draw_params = {
                "matchColor": (0, 255, 0),  # draw matches in green color
                "singlePointColor": None,
                # TODO: debug how to filter matched_point_pairs using inlier_flags
                "matchesMask": inlier_flags,  # draw only inliers
                "flags": 2,
            }

            display_feature_matches = cv2.drawMatches(
                alignment_image,
                source_features,
                display_gray,
                destination_features,
                good_matches,
                None,
                **draw_params,
            )

            InteractionUtils.show(
                f"Matches for {field_block_name}", display_feature_matches, 0
            )
        return matched_point_pairs
