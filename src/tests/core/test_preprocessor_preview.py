# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Factory preprocessor preview JPEG helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from src.core.process_sheet import load_tuning_config, read_and_preprocess_sheet
from src.core.run_log.kinds import KIND_FILE_PREPROCESSING
from src.core.run_log.preprocessor_preview import (
    ATTR_PREVIEW_POST,
    ATTR_PREVIEW_PRE,
    ATTR_PREVIEW_STEPS,
    downscale_for_preview,
    shape_hw,
    should_export_preview_steps,
    write_preprocessor_previews,
)
from src.core.run_log.trace import EventTrace
from src.utils.debug_images import DebugLevel
from src.utils.sheet_context import SheetContext

if TYPE_CHECKING:
    from pathlib import Path


def test_downscale_keeps_aspect(tmp_path: Path) -> None:
    del tmp_path
    image = np.full((400, 200), 180, dtype=np.uint8)
    preview = downscale_for_preview(image, max_edge=100)
    assert shape_hw(preview) == [100, 50]


def test_write_preprocessor_previews_writes_pre_and_post(tmp_path: Path) -> None:
    pre = np.full((300, 200), 40, dtype=np.uint8)
    post = np.full((280, 180), 200, dtype=np.uint8)
    attrs = write_preprocessor_previews(
        pre_image=pre,
        post_image=post,
        preview_dir=tmp_path,
        sheet_stem="angle-1",
        preprocessor_snake="crop_page",
        max_edge=80,
    )
    assert attrs["pre_shape"] == [300, 200]
    assert attrs["post_shape"] == [280, 180]
    assert attrs[ATTR_PREVIEW_PRE] == "angle-1/crop_page/pre.jpg"
    assert attrs[ATTR_PREVIEW_POST] == "angle-1/crop_page/post.jpg"
    assert ATTR_PREVIEW_STEPS not in attrs
    pre_path = tmp_path / "angle-1" / "crop_page" / "pre.jpg"
    post_path = tmp_path / "angle-1" / "crop_page" / "post.jpg"
    assert pre_path.is_file()
    assert post_path.is_file()
    assert pre_path.stat().st_size < 20_000
    loaded = cv2.imread(str(pre_path), cv2.IMREAD_GRAYSCALE)
    assert loaded is not None
    assert max(loaded.shape) <= 80


def test_write_preprocessor_previews_mid_steps_when_enabled(tmp_path: Path) -> None:
    pre = np.full((100, 80), 40, dtype=np.uint8)
    post = np.full((90, 70), 200, dtype=np.uint8)
    step = np.full((95, 75), 120, dtype=np.uint8)
    attrs = write_preprocessor_previews(
        pre_image=pre,
        post_image=post,
        preview_dir=tmp_path,
        sheet_stem="sheet",
        preprocessor_snake="crop_page",
        mid_steps=[{"id": "canny_edges", "label": "Canny Edges", "image": step}],
        include_steps=True,
        max_edge=60,
    )
    steps = attrs[ATTR_PREVIEW_STEPS]
    assert isinstance(steps, list)
    assert len(steps) == 1
    assert steps[0]["id"] == "canny_edges"
    assert steps[0]["path"] == "sheet/crop_page/steps/canny_edges.jpg"
    assert (tmp_path / "sheet" / "crop_page" / "steps" / "canny_edges.jpg").is_file()


def test_should_export_preview_steps_respects_show_image_level() -> None:
    class _Outputs:
        def __init__(self, level: int) -> None:
            self.show_image_level = level

    assert not should_export_preview_steps(_Outputs(int(DebugLevel.RESULTS)))
    assert should_export_preview_steps(_Outputs(int(DebugLevel.STEPS)))
    assert should_export_preview_steps(_Outputs(int(DebugLevel.ALL)))


def test_should_export_preview_steps_per_preprocessor_map() -> None:
    outputs = SimpleNamespace(
        show_image_level=int(DebugLevel.RESULTS),
        factory_preview_steps={"CropPage": True, "GaussianBlur": False},
    )
    assert should_export_preview_steps(outputs, "CropPage")
    assert not should_export_preview_steps(outputs, "GaussianBlur")
    assert not should_export_preview_steps(outputs, "FeatureBasedAlignment")
    assert not should_export_preview_steps(outputs, None)


def test_should_export_preview_steps_star_enables_all() -> None:
    outputs = SimpleNamespace(
        show_image_level=0,
        factory_preview_steps={"*": True},
    )
    assert should_export_preview_steps(outputs, "CropPage")
    assert should_export_preview_steps(outputs, None)


@pytest.mark.parametrize("has_preview_dir", [True, False])
def test_preprocessing_span_records_the_sheet_image(
    tmp_path: Path, *, has_preview_dir: bool
) -> None:
    page = np.full((300, 200), 180, dtype=np.uint8)
    sheet_path = tmp_path / "scan-1.png"
    cv2.imwrite(str(sheet_path), page)
    tuning_config = load_tuning_config(None, "default")
    template = SimpleNamespace(
        tuning_config=tuning_config,
        alignment={},
        apply_preprocessors=lambda _context, gray, colored: (gray, colored, template),
    )
    context = SheetContext.create_for_file(sheet_path, tuning_config, sheet_id="s1")
    context.event_trace = EventTrace(sheet_id="s1")
    context.preprocessor_preview_dir = tmp_path / "out" if has_preview_dir else None

    read_and_preprocess_sheet(context, template, None)

    finished = [
        event
        for event in context.event_trace.get_events()
        if event["kind"] == KIND_FILE_PREPROCESSING and event["status"] == "finished"
    ]
    attrs = finished[0].get("attrs") or {}
    if has_preview_dir:
        assert attrs["preview_sheet"] == "scan-1/sheet.jpg"
        assert (tmp_path / "out" / attrs["preview_sheet"]).is_file()
    else:
        assert "preview_sheet" not in attrs
