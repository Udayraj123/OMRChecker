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
    marker_cropper: CropOnCustomMarkers | CropOnDotLines

    def __init__(
        self, options, relative_dir, debug_images, default_processing_image_shape
    ) -> None:
        super().__init__(
            options, relative_dir, debug_images, default_processing_image_shape
        )
        if self.options["type"] == "FOUR_MARKERS":
            self.marker_cropper = CropOnCustomMarkers(
                options, relative_dir, debug_images, default_processing_image_shape
            )
        else:
            # TODO: convex hull method for the sparse blobs
            self.marker_cropper = CropOnDotLines(
                options, relative_dir, debug_images, default_processing_image_shape
            )

    @override
    def get_copy_for_sheet(self, debug_images) -> Self:
        sheet_pre_processor = super().get_copy_for_sheet(debug_images)
        sheet_pre_processor.marker_cropper = self.marker_cropper.get_copy_for_sheet(
            debug_images
        )
        return sheet_pre_processor

    @override
    def exclude_files(self) -> list[Path]:
        return self.marker_cropper.exclude_files()

    @override
    def __str__(self) -> str:
        return self.marker_cropper.__str__()

    @override
    def get_class_name(self) -> str:
        return "CropOnMarkers"

    @override
    def apply_filter(self, image, colored_image, template, file_path):
        self.last_run_metrics = {}
        self.marker_cropper.last_run_metrics = {}
        image, colored_image, template = self.marker_cropper.apply_filter(
            image, colored_image, template, file_path
        )
        nested_metrics = getattr(self.marker_cropper, "last_run_metrics", None)
        if isinstance(nested_metrics, dict) and nested_metrics:
            self.last_run_metrics = dict(nested_metrics)
        else:
            self.last_run_metrics = {"markers_ok": True}
        return image, colored_image, template
