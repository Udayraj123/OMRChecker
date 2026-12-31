# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import override

import cv2
import numpy as np

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)


class Levels(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "Levels"

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        options = self.options

        def output_level(value: float, low: float, high: float, gamma: float) -> float:
            if value <= low:
                return 0
            if value >= high:
                return 255
            inv_gamma = 1.0 / gamma
            return (((value - low) / (high - low)) ** inv_gamma) * 255

        self.tone_lookup_table = np.array(
            [
                output_level(
                    i,
                    int(255 * options.get("low", 0)),
                    int(255 * options.get("high", 1)),
                    options.get("gamma", 1.0),
                )
                for i in range(256)
            ]
        ).astype("uint8")

    @override
    def apply_filter(self, image, _colored_image, _template, _file_path):
        return cv2.LUT(image, self.tone_lookup_table), _colored_image, _template
