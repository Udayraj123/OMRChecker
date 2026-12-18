# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Text watermark helpers for CheckedOMRs and share GIFs (OpenCV only)."""

from __future__ import annotations

from string import Formatter
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cv2.typing import MatLike

_POSITIONS = frozenset(
    {"bottom-right", "top-left", "top-right", "bottom-left", "center"}
)


def resolve_watermark_text(
    template: str, values: Mapping[str, Any] | None = None
) -> str:
    """Format watermark text; missing keys become empty strings (no KeyError)."""
    if not values:
        return template
    mapping = {key: "" for _, key, _, _ in Formatter().parse(template) if key}
    mapping.update({str(key): values[key] for key in values})
    return template.format_map(mapping)


def watermark_anchor(
    image_shape: tuple[int, ...],
    text_size: tuple[int, int],
    *,
    position: str | list[int] | tuple[int, int] = "bottom-right",
    margin: int = 20,
    baseline: int = 0,
) -> tuple[int, int]:
    """Return (x, y) for putText, clamped inside the image with margin."""
    height, width = image_shape[:2]
    text_width, text_height = text_size
    margin = max(0, int(margin))

    if isinstance(position, (list, tuple)) and len(position) == 2:
        x, y = int(position[0]), int(position[1])
    elif position == "top-left":
        x, y = margin, margin + text_height
    elif position == "top-right":
        x, y = width - text_width - margin, margin + text_height
    elif position == "bottom-left":
        x, y = margin, height - margin - baseline
    elif position == "center":
        x = (width - text_width) // 2
        y = (height + text_height - baseline) // 2
    else:
        # bottom-right default (unknown strings included)
        x = width - text_width - margin
        y = height - margin - baseline

    x = int(np.clip(x, margin, max(margin, width - text_width - margin)))
    y = int(
        np.clip(
            y,
            margin + text_height,
            max(margin + text_height, height - margin - baseline),
        )
    )
    return x, y


def _scaled_thickness(font_scale: float) -> int:
    return max(1, round(font_scale * 2))


def apply_text_watermark(
    image: MatLike,
    watermark_config: Mapping[str, Any] | None,
    *,
    field_values: Mapping[str, Any] | None = None,
) -> MatLike:
    """Overlay translucent text. No-op when config is missing or disabled."""
    if watermark_config is None or not watermark_config.get("enabled", False):
        return image

    text = resolve_watermark_text(
        str(watermark_config.get("text", "Processed using OMRChecker")),
        field_values,
    )
    if not text.strip():
        return image

    position = watermark_config.get("position", "bottom-right")
    if isinstance(position, str) and position not in _POSITIONS:
        position = "bottom-right"

    margin = int(watermark_config.get("margin", 20))
    opacity = float(np.clip(float(watermark_config.get("opacity", 0.5)), 0.0, 1.0))
    font_scale = float(watermark_config.get("font_scale", 1.0))
    color_values = watermark_config.get("color", [0, 180, 0])
    color = tuple(int(channel) for channel in color_values)

    is_gray = image.ndim == 2
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if is_gray else image.copy()
    if is_gray and list(color) == [0, 180, 0]:
        color = (0, 0, 0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = _scaled_thickness(font_scale)
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )

    # Shrink until the glyph fits inside the padded frame (no hard failure).
    max_width = max(1, canvas.shape[1] - 2 * margin)
    max_height = max(1, canvas.shape[0] - 2 * margin)
    while (
        text_width > max_width or text_height + baseline > max_height
    ) and font_scale > 0.2:
        font_scale *= 0.85
        thickness = _scaled_thickness(font_scale)
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

    x, y = watermark_anchor(
        canvas.shape,
        (text_width, text_height),
        position=position,
        margin=margin,
        baseline=baseline,
    )

    overlay = canvas.copy()
    cv2.putText(
        overlay,
        text,
        (x, y),
        font,
        font_scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )
    blended = cv2.addWeighted(canvas, 1.0 - opacity, overlay, opacity, 0)
    if is_gray:
        return cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)
    return blended
