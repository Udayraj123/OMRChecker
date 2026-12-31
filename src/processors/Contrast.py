# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import override

import cv2

from src.processors.contrast_stretch import auto_contrast_stretch
from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)


# Automatic brightness and contrast optimization with optional histogram clipping
def automatic_brightness_and_contrast(image, clip_hist_percent=1):
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    stretch = auto_contrast_stretch(hist.tolist(), clip_hist_percent)
    if stretch.is_identity:
        return image.copy(), 1.0, 0.0
    stretched_image = cv2.convertScaleAbs(image, alpha=stretch.alpha, beta=stretch.beta)
    return (stretched_image, stretch.alpha, stretch.beta)


class Contrast(ImageTemplatePreprocessor):
    __is_internal_preprocessor__ = False

    @override
    def get_class_name(self) -> str:
        return "Contrast"

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        tuning_options = self.tuning_options
        self.clip_hist_percent = tuning_options.get("clipPercentage", 1)
        self.alpha = tuning_options.get("alpha", 1.75)
        self.beta = tuning_options.get("beta", 0)
        self.mode = tuning_options.get("mode", "manual")

    @override
    def apply_filter(self, image, _colored_image, _template, _file_path):
        if self.mode == "auto":
            image, *_ = automatic_brightness_and_contrast(image, self.clip_hist_percent)
        else:
            image = cv2.convertScaleAbs(image, alpha=self.alpha, beta=self.beta)

        return image, _colored_image, _template
