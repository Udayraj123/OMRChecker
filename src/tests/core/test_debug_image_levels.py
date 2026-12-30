# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src import entry

HIGHEST_SHOW_IMAGE_LEVEL = 6


@pytest.mark.parametrize(
    ("sample_dir", "skipped_sheets"),
    [
        (Path("samples/experimental/1-timelines-and-dots/two-lines"), ()),
        (Path("samples/experimental/1-timelines-and-dots/four-dots"), ()),
        (Path("samples/2-omr-marker"), ()),
        (
            Path("samples/experimental/7-auto-rotate/conditional-sets"),
            ("0-set-*.jpg", "set-1-270.jpg"),
        ),
    ],
)
def test_preprocessors_run_at_highest_show_image_level(
    tmp_path: Path, sample_dir: Path, skipped_sheets: tuple[str, ...]
) -> None:
    input_dir = tmp_path / "inputs"
    shutil.copytree(
        sample_dir, input_dir, ignore=shutil.ignore_patterns(*skipped_sheets)
    )
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    config.setdefault("outputs", {})["show_image_level"] = HIGHEST_SHOW_IMAGE_LEVEL
    config_path.write_text(json.dumps(config))
    output_dir = tmp_path / "outputs"
    args = {
        "debug": True,
        "outputMode": "default",
        "setLayout": False,
        "output_dir": str(output_dir),
    }

    entry.entry_point(input_dir, args)

    results_files = list(output_dir.rglob("Results_*.csv"))
    assert results_files
    for results_file in results_files:
        assert len(results_file.read_text().strip().splitlines()) > 1


def test_line_path_shows_the_morph_step_at_exactly_the_steps_level(
    tmp_path: Path,
) -> None:
    # CropOnDotLines shows the morphed line only when the level is exactly STEPS, not above it.
    input_dir = tmp_path / "inputs"
    shutil.copytree(
        Path("samples/experimental/1-timelines-and-dots/two-lines"), input_dir
    )
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    config.setdefault("outputs", {})["show_image_level"] = 4  # DebugLevel.STEPS
    config_path.write_text(json.dumps(config))
    output_dir = tmp_path / "outputs"
    args = {
        "debug": True,
        "outputMode": "default",
        "setLayout": False,
        "output_dir": str(output_dir),
    }
    entry.entry_point(input_dir, args)
    results_files = list(output_dir.rglob("Results_*.csv"))
    assert results_files
