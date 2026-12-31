# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Downsized preprocessor pre/post (+ optional mid-step) JPEGs for factory3d."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.utils.debug_images import DebugLevel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from cv2.typing import MatLike

# Long edge for canvas-friendly factory miniatures (keeps aspect).
DEFAULT_MAX_EDGE = 160
_JPEG_QUALITY = 72

# Event attr keys (shared by every ``omr.file.preprocessor.*`` span).
ATTR_PREVIEW_PRE = "preview_pre"
ATTR_PREVIEW_POST = "preview_post"
ATTR_PRE_SHAPE = "pre_shape"
ATTR_POST_SHAPE = "post_shape"
ATTR_PREVIEW_STEPS = "preview_steps"
ATTR_PREVIEW_SHEET = "preview_sheet"


def shape_hw(image: MatLike) -> list[int]:
    """Return ``[height, width]`` for event attrs."""
    height, width = image.shape[:2]
    return [int(height), int(width)]


def downscale_for_preview(
    image: MatLike, *, max_edge: int = DEFAULT_MAX_EDGE
) -> MatLike:
    """Proportionally shrink so the long edge is at most ``max_edge``."""
    height, width = image.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_edge or long_edge == 0:
        return image
    scale = max_edge / float(long_edge)
    new_w = max(1, round(width * scale))
    new_h = max(1, round(height * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _factory_preview_steps_map(outputs: object) -> dict[str, bool]:
    """``outputs.factory_preview_steps`` → plain ``{processor_name: bool}``."""
    raw = getattr(outputs, "factory_preview_steps", None)
    if raw is None:
        return {}
    try:
        items = raw.items()
    except AttributeError:
        return {}
    return {str(key): bool(value) for key, value in items}


def should_export_preview_steps(
    outputs: object | None,
    preprocessor: str | None = None,
) -> bool:
    """Gate mid-step factory previews.

    True when ``show_image_level >= STEPS`` (all processors), or when
    ``outputs.factory_preview_steps`` opts in this preprocessor (or ``"*"``)
    without raising the global level — see mid-debug-deprecation.md.
    """
    if outputs is None:
        return False
    level = getattr(outputs, "show_image_level", 0)
    try:
        if int(level) >= int(DebugLevel.STEPS):
            return True
    except TypeError, ValueError:
        pass
    steps_by_preprocessor = _factory_preview_steps_map(outputs)
    if not steps_by_preprocessor:
        return False
    if steps_by_preprocessor.get("*"):
        return True
    return bool(preprocessor and steps_by_preprocessor.get(str(preprocessor)))


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return slug or "step"


def write_preview_jpeg(
    image: MatLike,
    path: Path,
    *,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> dict[str, object]:
    """Write a downsized JPEG; return shape metadata for the written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    preview = downscale_for_preview(image, max_edge=max_edge)
    ok, encoded = cv2.imencode(
        ".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY]
    )
    if not ok:
        msg = f"could not encode preprocessor preview JPEG for {path}"
        raise RuntimeError(msg)
    path.write_bytes(encoded.tobytes())
    return {
        "path": path.as_posix(),
        "shape": shape_hw(preview),
        "source_shape": shape_hw(image),
    }


def write_preprocessor_previews(  # noqa: PLR0913
    *,
    pre_image: MatLike,
    post_image: MatLike,
    preview_dir: Path,
    sheet_stem: str,
    preprocessor_snake: str,
    mid_steps: Sequence[dict[str, object]] | None = None,
    include_steps: bool = False,
    max_edge: int = DEFAULT_MAX_EDGE,
) -> dict[str, object]:
    """Write ``pre.jpg`` / ``post.jpg`` (+ optional ``steps/``) for one preprocessor.

    Relative paths are under ``preview_dir`` so exporters can relocate the tree.
    ``mid_steps`` entries: ``{id, label, image}`` (image is a MatLike).
    """
    rel_root = f"{sheet_stem}/{preprocessor_snake}"
    out_dir = preview_dir / sheet_stem / preprocessor_snake
    pre_meta = write_preview_jpeg(pre_image, out_dir / "pre.jpg", max_edge=max_edge)
    post_meta = write_preview_jpeg(post_image, out_dir / "post.jpg", max_edge=max_edge)
    attrs: dict[str, object] = {
        ATTR_PRE_SHAPE: shape_hw(pre_image),
        ATTR_POST_SHAPE: shape_hw(post_image),
        ATTR_PREVIEW_PRE: f"{rel_root}/pre.jpg",
        ATTR_PREVIEW_POST: f"{rel_root}/post.jpg",
        "preview_pre_shape": pre_meta["shape"],
        "preview_post_shape": post_meta["shape"],
    }
    step_attrs: list[dict[str, object]] = []
    if include_steps and mid_steps:
        steps_dir = out_dir / "steps"
        for index, step in enumerate(mid_steps):
            image = step.get("image")
            if not isinstance(image, np.ndarray):
                continue
            raw_id = str(step.get("id") or step.get("label") or f"step_{index}")
            step_id = _slug(raw_id)
            label = str(step.get("label") or step_id)
            meta = write_preview_jpeg(
                image, steps_dir / f"{step_id}.jpg", max_edge=max_edge
            )
            step_attrs.append(
                {
                    "id": step_id,
                    "label": label,
                    "path": f"{rel_root}/steps/{step_id}.jpg",
                    "shape": meta["shape"],
                }
            )
    if step_attrs:
        attrs[ATTR_PREVIEW_STEPS] = step_attrs
    return attrs


def write_sheet_image_preview(
    image: MatLike, *, preview_dir: Path, sheet_stem: str
) -> dict[str, object]:
    """Write ``sheet.jpg``, the image detection reads, for any template."""
    relative_path = f"{sheet_stem}/sheet.jpg"
    write_preview_jpeg(image, preview_dir / relative_path)
    return {ATTR_PREVIEW_SHEET: relative_path}
