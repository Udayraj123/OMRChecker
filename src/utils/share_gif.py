# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Build a compressed share GIF from CheckedOMRs (Pillow imported lazily)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.utils.logger import logger
from src.utils.watermark import apply_text_watermark

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from cv2.typing import MatLike

_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def list_checked_images(checked_dir: Path) -> list[Path]:
    if not checked_dir.is_dir():
        return []
    return sorted(
        path
        for path in checked_dir.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )


def sample_image_paths(paths: Sequence[Path], sample_count: int) -> list[Path]:
    if sample_count <= 0 or not paths:
        return []
    if len(paths) <= sample_count:
        return list(paths)
    # Even stride so a long batch still shows start/middle/end sheets.
    indexes = np.linspace(0, len(paths) - 1, num=sample_count, dtype=int)
    return [paths[int(index)] for index in indexes]


def resize_for_share(image: MatLike, max_width: int) -> MatLike:
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    width = max_width
    height = max(1, round(image.shape[0] * scale))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def frame_to_rgb(image: MatLike) -> MatLike:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def build_share_frames(
    image_paths: Sequence[Path],
    *,
    max_width: int,
    watermark_config: Mapping[str, Any] | None,
    end_card_count: int,
) -> list[MatLike]:
    frames: list[MatLike] = []
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            logger.warning(f"Skipping unreadable share-gif frame: {path}")
            continue
        resized = resize_for_share(image, max_width)
        frames.append(frame_to_rgb(resized))

    if not frames:
        return []

    end_card_count = max(0, int(end_card_count))
    if (
        end_card_count == 0
        or watermark_config is None
        or not watermark_config.get("enabled", False)
    ):
        return frames

    # End cards reuse the last frame geometry; keep stamp centered and opaque.
    end_card_watermark = {
        **dict(watermark_config),
        "opacity": max(float(watermark_config.get("opacity", 0.55)), 0.85),
        "position": "center",
    }
    blank_card = np.full_like(frames[-1], 245)
    card_bgr = cv2.cvtColor(blank_card, cv2.COLOR_RGB2BGR)
    stamped = apply_text_watermark(card_bgr, end_card_watermark)
    card_rgb = frame_to_rgb(stamped)
    frames.extend([card_rgb] * end_card_count)
    return frames


def write_share_gif(
    frames: Sequence[MatLike],
    output_path: Path,
    *,
    duration_ms: int,
) -> Path | None:
    if not frames:
        return None
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        logger.warning(
            "Pillow is required to write share.gif; install the project deps and retry"
        )
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame) for frame in frames]
    # Adaptive palette keeps social uploads small without a new native dependency.
    first, *rest = [
        frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in pil_frames
    ]
    first.save(
        output_path,
        save_all=True,
        append_images=rest,
        duration=max(50, int(duration_ms)),
        loop=0,
        optimize=True,
    )
    return output_path


def create_share_gif_from_checked_dir(
    checked_dir: Path,
    output_path: Path,
    share_config: Mapping[str, Any],
    watermark_config: Mapping[str, Any] | None,
) -> Path | None:
    if not share_config.get("enabled", False):
        return None

    paths = sample_image_paths(
        list_checked_images(checked_dir),
        int(share_config.get("sample_count", 25)),
    )
    frames = build_share_frames(
        paths,
        max_width=int(share_config.get("max_width", 640)),
        watermark_config=watermark_config,
        end_card_count=int(share_config.get("end_card_count", 3)),
    )
    written = write_share_gif(
        frames,
        output_path,
        duration_ms=int(share_config.get("duration_ms", 400)),
    )
    if written is not None:
        logger.info(f"Wrote share GIF ({len(frames)} frames) to '{written}'")
    return written
