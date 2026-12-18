# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""OCR EasyOCR preprocess defaults (Otsu / upscale) and config overrides."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from src.algorithm.template.detection.ocr.lib.easyocr import (
    EasyOCR,
    resolve_ocr_read_options,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.parsing import open_config_with_defaults

if TYPE_CHECKING:
    from pathlib import Path


def test_config_defaults_enable_otsu_with_upscale() -> None:
    ocr = CONFIG_DEFAULTS.ocr
    assert ocr.useOtsu is True
    assert ocr.upscale == 3
    assert ocr.confidenceThreshold == 0.8
    assert ocr.allowlist == ""


def test_config_schema_accepts_ocr_use_otsu_flag(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "ocr": {
                    "useOtsu": False,
                    "upscale": 1,
                    "confidenceThreshold": 0.5,
                    "allowlist": "0123456789",
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = open_config_with_defaults(
        config_path, {"outputMode": "default", "debug": False}
    )
    assert loaded.ocr.useOtsu is False
    assert loaded.ocr.upscale == 1
    assert loaded.ocr.confidenceThreshold == 0.5
    assert loaded.ocr.allowlist == "0123456789"


def test_prepare_ocr_image_applies_otsu_when_enabled() -> None:
    image = np.tile(np.linspace(40, 220, 64, dtype=np.uint8), (32, 1))
    prepared, scale = EasyOCR.prepare_ocr_image(image, use_otsu=True, upscale=2.0)
    assert scale == 2.0
    assert prepared.shape == (64, 128)
    assert set(np.unique(prepared).tolist()).issubset({0, 255})


def test_prepare_ocr_image_skips_otsu_when_disabled() -> None:
    image = np.tile(np.linspace(40, 220, 64, dtype=np.uint8), (32, 1))
    prepared, scale = EasyOCR.prepare_ocr_image(image, use_otsu=False, upscale=1.0)
    assert scale == 1.0
    np.testing.assert_array_equal(prepared, image)


def test_resolve_ocr_read_options_block_overrides_config() -> None:
    tuning = SimpleNamespace(
        ocr=SimpleNamespace(
            confidenceThreshold=0.8,
            useOtsu=True,
            upscale=3,
            allowlist="",
        )
    )
    field_block = SimpleNamespace(
        ocr={
            "confidenceThreshold": 0.55,
            "useOtsu": False,
            "upscale": 1.5,
            "allowlist": "ABC",
        }
    )
    assert resolve_ocr_read_options(tuning, field_block) == {
        "confidence_threshold": 0.55,
        "use_otsu": False,
        "upscale": 1.5,
        "allowlist": "ABC",
    }
