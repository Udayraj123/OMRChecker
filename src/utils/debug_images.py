# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from collections import defaultdict
from enum import IntEnum
from typing import TYPE_CHECKING

from src.utils.image import ImageUtils
from src.utils.interaction import InteractionUtils
from src.utils.logger import logger
from src.utils.math import MathUtils

if TYPE_CHECKING:
    from pathlib import Path


class DebugLevel(IntEnum):
    """Values of outputs.show_image_level / save_image_level, cumulative upwards."""

    RESULTS = 1
    ALIGNMENT = 2
    MATCHES = 3
    STEPS = 4
    INTERMEDIATES = 5
    ALL = 6


class DebugImages:
    def __init__(self, tuning_config) -> None:
        self.gray_images = defaultdict(list)
        self.colored_images = defaultdict(list)
        self.tuning_config = tuning_config
        self.save_image_level = tuning_config.outputs.save_image_level
        self.show_image_level = tuning_config.outputs.show_image_level
        self.collected_images = []

    def is_enabled(self, level: int) -> bool:
        return self.show_image_level >= level

    def is_shown(self, level: int, *, on_failure: bool = False) -> bool:
        """Failures are shown from RESULTS upwards, other views from their own level."""
        return self.is_enabled(level) or (
            on_failure and self.is_enabled(DebugLevel.RESULTS)
        )

    def show_image(  # noqa: PLR0913
        self,
        level,
        title,
        image,
        *,
        on_failure=False,
        pause=1,
        resize_to_width=False,
        resize_to_height=False,
        reset_pos=None,
        config=None,
    ) -> None:
        if self.is_shown(level, on_failure=on_failure):
            InteractionUtils.show(
                title,
                image,
                pause=pause,
                resize_to_width=resize_to_width,
                resize_to_height=resize_to_height,
                reset_pos=reset_pos,
                config=config,
            )

    def show_stack(  # noqa: PLR0913
        self,
        level,
        title,
        images,
        *,
        on_failure=False,
        pause=1,
        resize_to_width=False,
        resize_to_height=False,
        reset_pos=None,
        config=None,
    ) -> None:
        if self.is_shown(level, on_failure=on_failure):
            hstack = ImageUtils.get_padded_hstack(images)
            InteractionUtils.show(
                title,
                hstack,
                pause=pause,
                resize_to_width=resize_to_width,
                resize_to_height=resize_to_height,
                reset_pos=reset_pos,
                config=config,
            )

    def collect_images(self, level, *images) -> None:
        if self.is_enabled(level):
            self.collected_images.extend(images)

    def show_collected(  # noqa: PLR0913
        self,
        level,
        title,
        *,
        on_failure=False,
        pause=1,
        resize_to_width=False,
        resize_to_height=False,
        reset_pos=None,
        config=None,
    ) -> None:
        if self.collected_images:
            self.show_stack(
                level,
                title,
                self.collected_images,
                on_failure=on_failure,
                pause=pause,
                resize_to_width=resize_to_width,
                resize_to_height=resize_to_height,
                reset_pos=reset_pos,
                config=config,
            )

    def clear_collected(self) -> None:
        self.collected_images = []

    def append_save_image(
        self, title, debug_levels, gray_image=None, colored_image=None
    ) -> None:
        if not isinstance(title, str):
            msg = f"title={title} is not a string"
            raise TypeError(msg)
        if isinstance(debug_levels, int):
            debug_levels = [debug_levels]
        debug_levels = [
            level for level in debug_levels if int(level) <= self.save_image_level
        ]
        if not debug_levels:
            return
        gray_image_copy, colored_image_copy = None, None
        if gray_image is not None:
            gray_image_copy = gray_image.copy()
        if colored_image is not None:
            colored_image_copy = colored_image.copy()
        for level in debug_levels:
            if gray_image_copy is not None:
                self.gray_images[level].append([title, gray_image_copy])
            if colored_image_copy is not None:
                self.colored_images[level].append([title, colored_image_copy])

    def save_image_stacks(
        self, file_path: Path, save_marked_dir: Path, stack_level=None, images_per_row=4
    ) -> None:
        stack_level = self.save_image_level if stack_level is None else stack_level
        if self.save_image_level >= int(stack_level):
            stem = file_path.stem

            if len(self.gray_images[stack_level]) > 0:
                logger.info(
                    f"Gray Stack level: {stack_level}",
                    [title for title, _ in self.gray_images[stack_level]],
                )
                stack_image = self.get_result_hstack(
                    self.gray_images[stack_level], images_per_row
                )
                stack_path = f"{save_marked_dir}/stack/{stem}_{stack_level!s}_stack.jpg"
                logger.info(f"Saved stack image to: {stack_path}")
                ImageUtils.save_img(stack_path, stack_image)
            else:
                logger.info(
                    f"Note: Nothing to save for gray image. Stack level: {self.save_image_level}"
                )

            if len(self.colored_images[stack_level]) > 0:
                logger.info(
                    f"Colored Stack level: {stack_level}",
                    [title for title, _ in self.colored_images[stack_level]],
                )
                colored_stack_image = self.get_result_hstack(
                    self.colored_images[stack_level], images_per_row
                )
                colored_stack_path = (
                    f"{save_marked_dir}/stack/colored/{stem}_{stack_level!s}_stack.jpg"
                )
                logger.info(f"Saved colored stack image to: {colored_stack_path}")

                ImageUtils.save_img(
                    colored_stack_path,
                    colored_stack_image,
                )
            else:
                logger.info(
                    f"Note: Nothing to save for colored image. Stack level: {self.save_image_level}"
                )

    def get_result_hstack(self, titles_and_images, images_per_row):
        config = self.tuning_config
        _display_height, display_width = config.outputs.display_image_dimensions

        # TODO: attach title text as header to each stack image!
        images = ImageUtils.resize_multiple(
            [image for _title, image in titles_and_images], display_width
        )
        image_rows = MathUtils.chunks(images, images_per_row)
        image_grid = ImageUtils.get_vstack_image_grid(image_rows)
        return ImageUtils.resize_single(
            image_grid,
            min(
                len(titles_and_images) * display_width // 3,
                int(display_width * 2.5),
            ),
        )

    def reset_all_save_img(self) -> None:
        for level in DebugLevel:
            self.gray_images[level] = []
            self.colored_images[level] = []
