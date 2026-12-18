# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import override

import cv2

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)


class GaussianBlur(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "GaussianBlur"

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        options = self.options
        self.kSize = tuple(int(x) for x in options.get("kSize", (3, 3)))
        self.sigmaX = int(options.get("sigmaX", 0))

    @override
    def apply_filter(self, image, _colored_image, _template, _file_path):
        image = cv2.GaussianBlur(image, self.kSize, self.sigmaX)
        return image, _colored_image, _template
