# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""TS patch helpers and Python layout/estimate stay in sync for origin deltas."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from src.core.estimate_run import estimate_run
from src.core.template_preview import get_template_layout, load_template

SAMPLE_DIR = Path("samples/1-mobile-camera")
# Same delta documented for the TypeScript applyBlockOriginDelta helper.
ORIGIN_DX = 10
ORIGIN_DY = 5


def _block_by_name(layout: dict, name: str) -> dict:
    return next(block for block in layout["field_blocks"] if block["name"] == name)


def _write_template(tmp_path: Path, template: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template), encoding="utf-8")
    config_src = SAMPLE_DIR / "config.json"
    if config_src.exists():
        (tmp_path / "config.json").write_text(
            config_src.read_text(encoding="utf-8"), encoding="utf-8"
        )
    for asset in SAMPLE_DIR.glob("*.jpg"):
        (tmp_path / asset.name).write_bytes(asset.read_bytes())
    return path


def test_origin_delta_shifts_only_that_block_layout(tmp_path: Path) -> None:
    template = json.loads((SAMPLE_DIR / "template.json").read_text(encoding="utf-8"))
    block_name = next(iter(template["fieldBlocks"]))
    base_path = _write_template(tmp_path / "base", template)
    base_layout = get_template_layout(
        load_template(base_path, tmp_path / "base" / "config.json")
    )
    base_block = _block_by_name(base_layout, block_name)

    patched = deepcopy(template)
    origin = patched["fieldBlocks"][block_name]["origin"]
    patched["fieldBlocks"][block_name]["origin"] = [
        origin[0] + ORIGIN_DX,
        origin[1] + ORIGIN_DY,
    ]
    patched_path = _write_template(tmp_path / "patched", patched)
    patched_layout = get_template_layout(
        load_template(patched_path, tmp_path / "patched" / "config.json")
    )
    patched_block = _block_by_name(patched_layout, block_name)

    assert patched_block["bounding_box_origin"] == [
        base_block["bounding_box_origin"][0] + ORIGIN_DX,
        base_block["bounding_box_origin"][1] + ORIGIN_DY,
    ]
    base_boxes = [box for field in base_block["fields"] for box in field["scan_boxes"]]
    patched_boxes = [
        box for field in patched_block["fields"] for box in field["scan_boxes"]
    ]
    assert len(patched_boxes) == len(base_boxes)
    for before, after in zip(base_boxes, patched_boxes, strict=True):
        assert after["x"] == before["x"] + ORIGIN_DX
        assert after["y"] == before["y"] + ORIGIN_DY

    other_base = [b for b in base_layout["field_blocks"] if b["name"] != block_name]
    other_patched = [
        b for b in patched_layout["field_blocks"] if b["name"] != block_name
    ]
    assert other_patched == other_base


def test_origin_delta_keeps_estimate_run_tallies(tmp_path: Path) -> None:
    template = json.loads((SAMPLE_DIR / "template.json").read_text(encoding="utf-8"))
    block_name = next(iter(template["fieldBlocks"]))
    base_path = _write_template(tmp_path / "base", template)
    base_template = load_template(base_path, tmp_path / "base" / "config.json")
    base_estimate = estimate_run(base_template, sheet_count=1)

    patched = deepcopy(template)
    origin = patched["fieldBlocks"][block_name]["origin"]
    patched["fieldBlocks"][block_name]["origin"] = [
        origin[0] + ORIGIN_DX,
        origin[1] + ORIGIN_DY,
    ]
    patched_path = _write_template(tmp_path / "patched", patched)
    patched_template = load_template(patched_path, tmp_path / "patched" / "config.json")
    patched_estimate = estimate_run(patched_template, sheet_count=1)

    assert [
        (item.field_detection_type, item.field_count)
        for item in patched_estimate.field_type_estimates
    ] == [
        (item.field_detection_type, item.field_count)
        for item in base_estimate.field_type_estimates
    ]
    assert patched_estimate.seconds_per_sheet == base_estimate.seconds_per_sheet
    assert patched_estimate.warmup_seconds == base_estimate.warmup_seconds
