# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, Self, override

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)
from src.processors.internal.CropOnCustomMarkers import CropOnCustomMarkers
from src.processors.internal.CropOnDotLines import CropOnDotLines

if TYPE_CHECKING:
    from pathlib import Path


class CropOnMarkers(ImageTemplatePreprocessor):
    __is_internal_preprocessor__ = False
    instance: CropOnCustomMarkers | CropOnDotLines

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        if self.options["type"] == "FOUR_MARKERS":
            self.instance = CropOnCustomMarkers(
                options, relative_dir, debug_images, default_processing_image_shape
            )
        else:
            # TODO: convex hull method for the sparse blobs
            self.instance = CropOnDotLines(
                options, relative_dir, debug_images, default_processing_image_shape
            )

    @override
    def get_copy_for_sheet(self, debug_images) -> Self:
        sheet_pre_processor = super().get_copy_for_sheet(debug_images)
        sheet_pre_processor.instance = self.instance.get_copy_for_sheet(debug_images)
        return sheet_pre_processor

    @override
    def exclude_files(self) -> list[Path]:
        return self.instance.exclude_files()

    @override
    def __str__(self) -> str:
        return self.instance.__str__()

    @override
    def get_class_name(self) -> str:
        return "CropOnMarkers"

    @override
    def apply_filter(self, image, colored_image, template, file_path):
        self.last_run_metrics = {}
        self.instance.last_run_metrics = {}
        image, coloured_image, template = self.instance.apply_filter(
            image, colored_image, template, file_path
        )
        nested = getattr(self.instance, "last_run_metrics", None)
        if isinstance(nested, dict) and nested:
            self.last_run_metrics = dict(nested)
        else:
            self.last_run_metrics = {"markers_ok": True}
        return image, coloured_image, template
