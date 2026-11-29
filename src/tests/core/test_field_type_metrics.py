# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src import entry
from src.algorithm.template.detection.base.metrics import (
    merge_image_metrics_sections,
)

SAMPLE_DIR = Path("samples/3-answer-key/weighted-answers")
METRICS_FILE_PREFIX = "export default "


def run_sample_with_outputs(tmp_path: Path, outputs: dict) -> Path:
    input_dir = tmp_path / "inputs"
    shutil.copytree(SAMPLE_DIR, input_dir)
    (input_dir / "config.json").write_text(json.dumps({"outputs": outputs}))
    output_dir = tmp_path / "outputs"
    args = {
        "debug": True,
        "outputMode": "default",
        "setLayout": False,
        "output_dir": str(output_dir),
    }
    entry.entry_point(input_dir, args)
    return output_dir / "images"


def read_image_metrics(output_dir: Path, image_name: str) -> dict:
    metrics_text = (
        output_dir / "ImageMetrics" / f"metrics-{image_name}.js"
    ).read_text()
    assert metrics_text.startswith(METRICS_FILE_PREFIX)
    return json.loads(metrics_text.removeprefix(METRICS_FILE_PREFIX))


def test_image_metrics_export_writes_one_file_per_sheet(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"save_image_metrics": True})

    image_metrics = read_image_metrics(output_dir, "adrian_omr.png")

    assert list(image_metrics) == ["template_meta", "evaluation_meta"]
    assert list(image_metrics["template_meta"]) == [
        "is_multi_marked",
        "field_id_to_interpretation",
        "file_level_fallback_threshold",
        "confidence_metrics_for_file",
    ]
    assert (output_dir / "ImageMetrics" / "metrics-adrian_omr_2.png.js").is_file()


def test_confidence_metrics_are_empty_unless_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"save_image_metrics": True})

    confidence_metrics = read_image_metrics(output_dir, "adrian_omr.png")[
        "template_meta"
    ]["confidence_metrics_for_file"]

    assert confidence_metrics
    assert all(field_metrics == {} for field_metrics in confidence_metrics.values())


def test_confidence_metrics_are_filled_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(
        tmp_path, {"save_image_metrics": True, "show_confidence_metrics": True}
    )

    confidence_metrics = read_image_metrics(output_dir, "adrian_omr.png")[
        "template_meta"
    ]["confidence_metrics_for_file"]

    for field_label, field_metrics in confidence_metrics.items():
        assert field_metrics["field_label"] == field_label
        assert set(field_metrics["bubbles_in_doubt"]) == {
            "by_disparity",
            "by_jump",
            "global_higher",
            "global_lower",
        }


def test_image_metrics_sections_must_not_share_keys() -> None:
    assert merge_image_metrics_sections([{"a_key": 1}, {"b_key": 2}]) == {
        "a_key": 1,
        "b_key": 2,
    }
    with pytest.raises(ValueError, match="a_key"):
        merge_image_metrics_sections([{"a_key": 1}, {"a_key": 2}])
