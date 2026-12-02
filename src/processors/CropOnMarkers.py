# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Self

from typing_extensions import override

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)
from src.processors.internal.CropOnCustomMarkers import CropOnCustomMarkers
from src.processors.internal.CropOnDotLines import CropOnDotLines


class CropOnMarkers(ImageTemplatePreprocessor):
    __is_internal_preprocessor__ = False
    instance: CropOnCustomMarkers | CropOnDotLines

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.options["type"] == "FOUR_MARKERS":
            self.instance = CropOnCustomMarkers(*args, **kwargs)
        else:
            # TODO: convex hull method for the sparse blobs
            self.instance = CropOnDotLines(*args, **kwargs)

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
    def apply_filter(self, *args, **kwargs):
        image, coloured_image, template = self.instance.apply_filter(*args, **kwargs)
        return image, coloured_image, template
