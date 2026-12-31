# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import cv2
from PIL import Image


def get_size_in_kb(path):
    return Path(path).stat().st_size / 1000


def get_size_reduction(old_size, new_size) -> str:
    percent = 100 * (new_size - old_size) / old_size
    return f"({percent:.2f}%)"


def convert_image(image_path):
    with Image.open(image_path) as image:
        # Note: using hardcoded -4 as we're expected to receive .png or .PNG files only
        new_image_path = f"{image_path[:-4]}.jpg"
        image_to_save = image
        if image.mode != "RGB":
            image_to_save = image.convert("RGB")
        image_to_save.save(new_image_path, "JPEG", quality=90, optimize=True)

        return new_image_path


def get_capped_resize_dimensions(image_width, image_height, u_width, u_height):
    if u_height is None:
        if u_width is None:
            msg = "Both u_width and u_height unavailable"
            raise ValueError(msg)

        u_height = int(image_height * u_width / image_width)

    # Note: u_width takes priority over u_height in our utility (thus different from max_width semantics)
    if u_width is None:
        u_width = int(image_width * u_height / image_height)

    return u_width, u_height


def resize_util(image, u_width=None, u_height=None):
    w, h = image.size[:2]
    # Resize by width
    resized_width, resized_height = get_capped_resize_dimensions(
        w, h, u_width=u_width, u_height=None
    )

    if u_height is not None and resized_height >= u_height:
        # Resize by height
        resized_width, resized_height = get_capped_resize_dimensions(
            w, h, u_width=None, u_height=u_height
        )

    if resized_height == h and resized_width == w:
        # No need to resize
        return image

    return image.resize(
        (int(resized_width), int(resized_height)), Image.Resampling.LANCZOS
    )


TEMP_DIRECTORY = Path(".tmp")


def resize_image_and_save(image_path: Path, max_width: int, max_height: int):
    stem, suffix = image_path.stem, image_path.suffix
    if not TEMP_DIRECTORY.exists():
        TEMP_DIRECTORY.mkdir()
    temp_image_path = TEMP_DIRECTORY / f"{stem}-tmp{suffix}"
    with Image.open(image_path) as image:
        old_image_size = image.size[:2]
        w, h = old_image_size
        resized = False
        new_image_size = image.size
        if h > max_height or w > max_width:
            image_to_save = resize_util(image, u_width=max_width, u_height=max_height)
            resized = True
            new_image_size = image_to_save.size
            image_to_save.save(str(temp_image_path))

        return resized, temp_image_path, old_image_size, new_image_size


def load_image(file_path):
    # Wrapper to load images from available extensions
    # Check for corrupt files
    return cv2.imread(file_path)
