# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
from typing_extensions import override

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)


class MedianBlur(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "MedianBlur"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        options = self.options
        self.kSize = int(options.get("kSize", 5))

    @override
    def apply_filter(self, image, _colored_image, _template, _file_path):
        return cv2.medianBlur(image, self.kSize), _colored_image, _template
