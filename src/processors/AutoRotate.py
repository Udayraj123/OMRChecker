# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

import cv2

from src.processors.exceptions import SheetDetectionError
from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)
from src.utils.debug_images import DebugLevel
from src.utils.image import ImageUtils
from src.utils.logger import logger

if TYPE_CHECKING:
    from pathlib import Path


class AutoRotate(ImageTemplatePreprocessor):
    __is_internal_preprocessor__ = False

    @override
    def get_class_name(self) -> str:
        return "AutoRotate"

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        self.reference_image = ImageUtils.read_grayscale_reference(
            self.get_relative_path(self.options["referenceImage"]),
            "Reference image for AutoRotate",
        )
        self.marker_dimensions = self.options.get("markerDimensions", None)
        self.resized_reference = self.reference_image
        self.threshold = self.options.get("threshold", None)
        if self.marker_dimensions:
            self.resized_reference = ImageUtils.resize_to_dimensions(
                self.marker_dimensions, self.reference_image
            )

    @override
    def apply_filter(self, image, colored_image, _template, _file_path):
        debug_images = self.debug_images
        best_match_score, best_rotation = -1, None
        rotations = [
            None,
            cv2.ROTATE_90_CLOCKWISE,
            cv2.ROTATE_180,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        ]
        for rotation in rotations:
            rotated_img = image
            if rotation is not None:
                rotated_img = ImageUtils.rotate(
                    image, rotation, keep_original_shape=True
                )
            # TODO: find a better suited template matching for white images.
            match_scores = cv2.matchTemplate(
                rotated_img, self.resized_reference, cv2.TM_CCOEFF_NORMED
            )
            _min_val, match_score, _min_loc, _max_loc = cv2.minMaxLoc(match_scores)

            debug_images.show_image(
                DebugLevel.INTERMEDIATES,
                "Template matching result",
                match_scores,
                pause=0,
            )
            debug_images.show_stack(
                DebugLevel.INTERMEDIATES,
                f"Template Matching for rotation: {'No Rotation' if rotation is None else 90 * (1 + rotation)} ({match_score:.2f})",
                [rotated_img, self.resized_reference],
            )

            if match_score > best_match_score:
                best_match_score = match_score
                best_rotation = rotation

        if self.threshold is not None and self.threshold["value"] > best_match_score:
            if self.threshold["passthrough"]:
                logger.warning(
                    "The autorotate score is below threshold. Continuing due to passthrough flag."
                )
            else:
                logger.error(
                    "The autorotate score is below threshold. Adjust your threshold or check the reference marker and input image."
                )
                msg = "The autorotate score is below threshold"
                raise SheetDetectionError(
                    msg,
                    stage="preprocess.AutoRotate",
                    code="ROTATION_MARKER_NOT_FOUND",
                    suggested_actions=[
                        "Set outputs.show_image_level to 4 to inspect rotation matching",
                        "Check AutoRotate referenceImage and threshold.value",
                    ],
                    details={"preprocessor": "AutoRotate"},
                )

        logger.info(
            f"AutoRotate Applied with rotation {best_rotation} and value {best_match_score}"
        )
        if best_rotation is None:
            return image, colored_image, _template

        image = ImageUtils.rotate(image, best_rotation, keep_original_shape=True)

        debug_images.show_image(
            DebugLevel.STEPS,
            f"Image after AutoRotate: rotation - {best_rotation}",
            image,
            pause=1,
        )
        if self.tuning_config.outputs.colored_outputs_enabled:
            colored_image = ImageUtils.rotate(
                colored_image, best_rotation, keep_original_shape=True
            )
        return image, colored_image, _template

    @override
    def exclude_files(self) -> list[Path]:
        path = self.get_relative_path(self.options["referenceImage"])
        return [path]
