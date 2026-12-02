# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
from typing_extensions import override

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)


class GaussianBlur(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "GaussianBlur"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        options = self.options
        self.kSize = tuple(int(x) for x in options.get("kSize", (3, 3)))
        self.sigmaX = int(options.get("sigmaX", 0))

    @override
    def apply_filter(self, image, _colored_image, _template, _file_path):
        image = cv2.GaussianBlur(image, self.kSize, self.sigmaX)
        return image, _colored_image, _template
