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
        source_features, des1 = SiftMatcher.sift.detectAndCompute(alignment_image, None)
        destination_features, des2 = SiftMatcher.sift.detectAndCompute(gray_image, None)

        logger.debug(
            f"SIFT: {field_block_name}: alignment_image.shape", alignment_image.shape
        )
        logger.debug(f"SIFT: {field_block_name}: gray_image.shape", gray_image.shape)
        logger.debug(
            f"SIFT: {field_block_name}: alignment_image", np.histogram(alignment_image)
        )
        logger.debug(f"SIFT: {field_block_name}: gray_image", np.histogram(gray_image))
        if des1 is None or des2 is None:
            return []
        matches = SiftMatcher.flann.knnMatch(des1, des2, k=2)

        # store all the good matches as per Lowe's ratio test.
        good = []
        displacement_pairs = []

        for pair in matches:
            if len(pair) < 2:
                continue
            m, n = pair
            # TODO: fix the max displacement filter for a more general case
            source_feature_point, destination_feature_point = (
                source_features[m.queryIdx].pt,
                destination_features[m.trainIdx].pt,
            )

            if (
                m.distance < n.distance
                and MathUtils.distance(source_feature_point, destination_feature_point)
                <= max_displacement
            ):
                good.append(m)
                # the "destination" matches from sift are actually "source" for warping because we want to reverse the matching positions onto the alignment image
                displacement_pairs.append(
                    [destination_feature_point, source_feature_point]
                )

        ordered = sorted(
            zip(good, displacement_pairs, strict=True),
            key=lambda item: (item[0].distance, item[0].queryIdx, item[0].trainIdx),
        )
        good = [item[0] for item in ordered]
        displacement_pairs = [item[1] for item in ordered]

        if len(good) > MIN_MATCH_COUNT:
            # store all if len(good)>MIN_MATCH_COUNT:
            src_pts = np.array(
                [source_features[m.queryIdx].pt for m in good], dtype=np.float32
            ).reshape(-1, 1, 2)
            dst_pts = np.array(
                [destination_features[m.trainIdx].pt for m in good], dtype=np.float32
            ).reshape(-1, 1, 2)

            logger.debug(f"SIFT: {field_block_name}: source points", src_pts)
            logger.debug(f"SIFT: {field_block_name}: destination points", dst_pts)

            # TODO: understand matches_mask and need of homography for SIFT
            homography_matrix, mask = cv2.findHomography(
                src_pts, dst_pts, cv2.RANSAC, max_displacement
            )
            matches_mask = mask.ravel().tolist()

            h, w = alignment_image.shape
            pts = np.array(
                [[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]], dtype=np.float32
            ).reshape(-1, 1, 2)
            dst = cv2.perspectiveTransform(pts, homography_matrix)
            logger.debug(f"SIFT: {field_block_name}: homography dst points", dst)

        else:
            logger.critical(
                f"Not enough matches are found - {len(good)}/{MIN_MATCH_COUNT}"
            )
            matches_mask = None
            dst = None

        if config.outputs.show_image_level >= DebugLevel.ALL:
            # Crop is a view of the page — never draw on gray_image in place.
            display_gray = gray_image.copy()
            if dst is not None:
                cv2.polylines(
                    display_gray,
                    [dst.astype(np.int32)],
                    True,  # noqa: FBT003
                    155,
                    3,
                    cv2.LINE_AA,
                )
            draw_params = {
                "matchColor": (0, 255, 0),  # draw matches in green color
                "singlePointColor": None,
                # TODO: debug how to filter displacement_pairs using matches_mask
                "matchesMask": matches_mask,  # draw only inliers
                "flags": 2,
            }

            display_feature_matches = cv2.drawMatches(
                alignment_image,
                source_features,
                display_gray,
                destination_features,
                good,
                None,
                **draw_params,
            )

            InteractionUtils.show(
                f"Matches for {field_block_name}", display_feature_matches, 0
            )
        return displacement_pairs
