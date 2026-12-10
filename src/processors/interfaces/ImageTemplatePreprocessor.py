# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Use all imports relative to root directory
from copy import copy as shallowcopy
from typing import TYPE_CHECKING, Any, Never, Self

from src.processors.internal.Processor import Processor
from src.utils.image import ImageUtils

if TYPE_CHECKING:
    from pathlib import Path

    from cv2.typing import MatLike


class ImageTemplatePreprocessor(Processor):
    """Base class for an extension that applies some preprocessing to the input image."""

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options,
            relative_dir,
        )
        self.debug_images = debug_images
        self.tuning_config = debug_images.tuning_config

        # Note: we're taking this at preProcessor level because it represents
        # the need of a preProcessor's coordinate system(e.g. zone selectors)
        self.processing_image_shape = options.get(
            "processingImageShape", default_processing_image_shape
        )
        self.output = options.get("output")

    def get_copy_for_sheet(self, debug_images) -> Self:
        sheet_pre_processor = shallowcopy(self)
        sheet_pre_processor.debug_images = debug_images
        return sheet_pre_processor

    def append_save_image(
        self, title, keys, gray_image=None, colored_image=None
    ) -> None:
        self.debug_images.append_save_image(title, keys, gray_image, colored_image)

    def get_relative_path(self, path):
        return self.relative_dir.joinpath(path)

    def apply_filter(
        self, _image, _colored_image, _template, _file_path
    ) -> tuple[MatLike, MatLike, Any]:
        """Apply filter to the image and returns modified image."""
        raise NotImplementedError

    def get_class_name(self) -> Never:
        raise NotImplementedError

    def resize_and_apply_filter(self, in_image, colored_image, _template, _file_path):
        config = self.tuning_config

        in_image = ImageUtils.resize_to_shape(self.processing_image_shape, in_image)

        if config.outputs.colored_outputs_enabled:
            colored_image = ImageUtils.resize_to_shape(
                self.processing_image_shape,
                colored_image,
            )

        out_image, colored_image, _template = self.apply_filter(
            in_image, colored_image, _template, _file_path
        )

        return out_image, colored_image, _template

    def exclude_files(self) -> list[Path]:
        """Return a list of file paths that should be excluded from processing."""
        return []
