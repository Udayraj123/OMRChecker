# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import numpy as np

from src.utils.watermark import (
    apply_text_watermark,
    resolve_watermark_text,
    watermark_anchor,
)


def test_resolve_watermark_text_missing_keys_are_empty() -> None:
    assert resolve_watermark_text("Roll:{Roll} Q:{q1}", {"Roll": "A1"}) == "Roll:A1 Q:"


def test_watermark_disabled_is_noop() -> None:
    blank = np.full((40, 40, 3), 255, dtype=np.uint8)
    assert np.array_equal(
        apply_text_watermark(blank, {"enabled": False, "text": "X"}), blank
    )


def test_watermark_preserves_grayscale_rank() -> None:
    gray = np.full((120, 200), 180, dtype=np.uint8)
    out = apply_text_watermark(
        gray, {"enabled": True, "text": "OMR", "opacity": 1.0, "position": "center"}
    )
    assert out.ndim == 2
    assert out.shape == gray.shape
    assert not np.array_equal(out, gray)


def test_watermark_long_text_clamps_instead_of_raising() -> None:
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    out = apply_text_watermark(
        image,
        {
            "enabled": True,
            "text": "VERY LONG WATERMARK TEXT THAT WOULD OVERFLOW",
            "font_scale": 3.0,
            "margin": 4,
            "opacity": 1.0,
        },
    )
    assert out.shape == image.shape


def test_watermark_anchor_custom_coords_are_clamped() -> None:
    x, y = watermark_anchor(
        (100, 100), (40, 10), position=[500, 500], margin=5, baseline=2
    )
    assert 5 <= x <= 55
    assert 15 <= y <= 93
