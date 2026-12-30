# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import pytest

from src.algorithm.template.template import Template
from src.core.process_sheet import process_sheet_with_template
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.sheet_context import SheetContext, SheetTimeoutError

SAMPLE_DIR = Path("samples/1-mobile-camera")
SHEET = SAMPLE_DIR / "MobileCamera" / "sheet1.jpg"


def build_template(output_dir: Path) -> Template:
    tuning_config = deepcopy(CONFIG_DEFAULTS)
    tuning_config.outputs.save_image_level = 1
    template = Template(SAMPLE_DIR / "template.json", tuning_config)
    template.reset_and_setup_for_directory(output_dir)
    return template


def process_with_deadline(template: Template, deadline: float | None = None):
    return process_sheet_with_template(
        file_path=SHEET,
        template=template,
        evaluation_config=None,
        output_mode="default",
        deadline=deadline,
    )


def collect_preprocessors(template: Template) -> list:
    pre_processors = list(template.get_pre_processors())
    return pre_processors + [
        pre_processor.marker_cropper
        for pre_processor in pre_processors
        if hasattr(pre_processor, "instance")
    ]


def test_each_sheet_gets_its_own_debug_images(tmp_path: Path) -> None:
    template = build_template(tmp_path)

    first = process_with_deadline(template)
    first_saved_titles = [
        title for title, _ in first.template.debug_images.gray_images[1]
    ]
    second = process_with_deadline(template)

    assert first.template.debug_images is not second.template.debug_images
    assert first_saved_titles
    assert [
        title for title, _ in first.template.debug_images.gray_images[1]
    ] == first_saved_titles
    assert not any(template.debug_images.gray_images.values())


def test_preprocessors_keep_no_per_sheet_state(tmp_path: Path) -> None:
    template = build_template(tmp_path)

    process_with_deadline(template)

    for pre_processor in collect_preprocessors(template):
        assert not hasattr(pre_processor, "debug_image"), pre_processor
        assert pre_processor.debug_images is template.debug_images


def test_expired_deadline_stops_the_sheet(tmp_path: Path) -> None:
    template = build_template(tmp_path)

    with pytest.raises(SheetTimeoutError, match=r"sheet1\.jpg"):
        process_with_deadline(template, deadline=time.monotonic() - 1)


def test_deadline_is_optional() -> None:
    sheet_context = SheetContext.create_for_file(SHEET, CONFIG_DEFAULTS)

    sheet_context.validate_deadline("preprocessing")

    assert sheet_context.deadline is None


def test_deadline_expires_after_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    sheet_context = SheetContext.create_for_file(
        SHEET, CONFIG_DEFAULTS, deadline=time.monotonic() + 5
    )
    sheet_context.validate_deadline("preprocessing")

    deadline = sheet_context.deadline
    assert deadline is not None
    monkeypatch.setattr(time, "monotonic", lambda: deadline + 1)
    with pytest.raises(SheetTimeoutError, match="detection"):
        sheet_context.validate_deadline("detection")
