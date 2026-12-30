# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Use all imports relative to root directory
from __future__ import annotations

from copy import copy as shallowcopy
from typing import TYPE_CHECKING, Any, Never, Self

from src.core.run_log.preprocessor_preview import should_export_preview_steps
from src.processors.internal.Processor import Processor
from src.utils.debug_images import DebugLevel
from src.utils.image import ImageUtils

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from cv2.typing import MatLike


def _slug_preview_id(title: str) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in title).strip("_").lower()
    return slug or "step"


def _levels_include_steps(debug_levels: int | Iterable[int]) -> bool:
    """True when any save level is at-or-above STEPS (factory mid-step band)."""
    level_list = [debug_levels] if isinstance(debug_levels, int) else list(debug_levels)
    return any(int(level) >= int(DebugLevel.STEPS) for level in level_list)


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
        self.last_run_metrics: dict[str, object] = {}
        # Optional mid-step mats for factory3d (global STEPS level or per-pp map).
        self.last_preview_steps: list[dict[str, object]] = []

    def get_copy_for_sheet(self, debug_images) -> Self:
        sheet_pre_processor = shallowcopy(self)
        sheet_pre_processor.debug_images = debug_images
        sheet_pre_processor.last_preview_steps = []
        sheet_pre_processor.last_run_metrics = {}
        return sheet_pre_processor

    def _preview_processor_name(self) -> str | None:
        try:
            return str(self.get_class_name())
        except NotImplementedError, AttributeError, TypeError:
            return type(self).__name__ or None

    def write_preview_step(self, step_id: str, label: str, image: MatLike) -> None:
        """Stash a mid-step debug image for factory3d.

        Gated by ``show_image_level >= STEPS`` or ``factory_preview_steps`` for
        this processor. Prefer ``append_save_image`` (STEPS+ keys); direct calls
        remain for mats that never enter save stacks.
        See docs/v2/factory3d/mid-debug-deprecation.md.
        """
        if not should_export_preview_steps(
            self.tuning_config.outputs,
            self._preview_processor_name(),
        ):
            return
        self.last_preview_steps.append(
            {"id": step_id, "label": label, "image": image.copy()}
        )

    def append_save_image(
        self, title, debug_levels, gray_image=None, colored_image=None
    ) -> None:
        """Save-stack helper; also feeds factory mid-steps when debug_levels include STEPS+.

        Long-term: new processors should rely on this single call instead of a
        separate ``write_preview_step``. ``DebugImages.append_save_image`` stays
        the disk/save authority; factory export is a side channel.
        """
        self.debug_images.append_save_image(
            title, debug_levels, gray_image, colored_image
        )
        if gray_image is not None and _levels_include_steps(debug_levels):
            self.write_preview_step(
                _slug_preview_id(str(title)), str(title), gray_image
            )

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
