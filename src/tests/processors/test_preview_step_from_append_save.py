# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""append_save_image feeds factory mid-steps when debug levels include STEPS+."""

from __future__ import annotations

from types import SimpleNamespace
from typing import override

import numpy as np

from src.processors.interfaces.ImageTemplatePreprocessor import (
    ImageTemplatePreprocessor,
)
from src.utils.debug_images import DebugImages, DebugLevel


class _StubProcessor(ImageTemplatePreprocessor):
    @override
    def get_class_name(self) -> str:
        return "StubProcessor"

    @override
    def apply_filter(
        self, image, colored_image, template, _file_path
    ) -> tuple[object, object, object]:
        return image, colored_image, template


def _processor(
    *,
    show_level: int,
    factory_preview_steps: dict[str, bool] | None = None,
) -> _StubProcessor:
    tuning = SimpleNamespace(
        outputs=SimpleNamespace(
            show_image_level=show_level,
            save_image_level=6,
            colored_outputs_enabled=False,
            factory_preview_steps=factory_preview_steps or {},
        )
    )
    debug = DebugImages(tuning)
    return _StubProcessor(
        options={},
        relative_dir=".",
        debug_images=debug,
        default_processing_image_shape=[100, 100],
    )


def test_append_save_image_records_preview_when_keys_include_steps() -> None:
    processor = _processor(show_level=int(DebugLevel.STEPS))
    image = np.full((40, 30), 90, dtype=np.uint8)
    processor.append_save_image("Morph Page", range(3, 7), image)
    assert len(processor.last_preview_steps) == 1
    assert processor.last_preview_steps[0]["id"] == "morph_page"
    assert processor.last_preview_steps[0]["label"] == "Morph Page"


def test_append_save_image_skips_preview_when_show_below_steps() -> None:
    processor = _processor(show_level=int(DebugLevel.RESULTS))
    image = np.full((40, 30), 90, dtype=np.uint8)
    processor.append_save_image("Morph Page", range(3, 7), image)
    assert processor.last_preview_steps == []


def test_append_save_image_skips_preview_when_keys_below_steps() -> None:
    processor = _processor(show_level=int(DebugLevel.ALL))
    image = np.full((40, 30), 90, dtype=np.uint8)
    processor.append_save_image("Low Only", [1, 2], image)
    assert processor.last_preview_steps == []


def test_append_save_image_records_when_factory_preview_steps_opts_in() -> None:
    """Per-pp map opts into mid-steps without raising show_image_level."""
    processor = _processor(
        show_level=int(DebugLevel.RESULTS),
        factory_preview_steps={"StubProcessor": True},
    )
    image = np.full((40, 30), 90, dtype=np.uint8)
    processor.append_save_image("Morph Page", range(3, 7), image)
    assert len(processor.last_preview_steps) == 1
    assert processor.last_preview_steps[0]["id"] == "morph_page"
