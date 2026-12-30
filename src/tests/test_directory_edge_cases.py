# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Directory-loop edge cases not covered by the configured sample runs."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.core.run_reporting import print_stats
from src.schemas.defaults import CONFIG_DEFAULTS
from src.tests.constants import ERRORS_CSV_PATH, RESULTS_CSV_PATH, SAMPLES_DIR
from src.tests.utils import extract_output_data, run_entry_point, setup_mocker_patches
from src.utils.image import ImageReadError, ImageUtils


# Answer-key exclusion moved to the configured using-image sample case.
# Only edge cases without a representative sample remain in this module.
def test_print_stats_with_zero_files_does_not_divide() -> None:
    print_stats(start_time=0, files_counter=0, tuning_config=CONFIG_DEFAULTS)


def test_unreadable_image_becomes_error_row(
    mocker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_mocker_patches(mocker)
    sample = SAMPLES_DIR / "1-mobile-camera"
    work = tmp_path / "corrupt-mix"
    work.mkdir()
    for name in ("template.json", "config.json", "omr_marker.jpg"):
        shutil.copy(sample / name, work / name)
    shutil.copy(sample / "MobileCamera" / "sheet1.jpg", work / "good.jpg")
    (work / "bad.jpg").write_bytes(b"not-an-image")

    monkeypatch.chdir(tmp_path)
    run_entry_point(work.relative_to(tmp_path), Path("outputs/corrupt-mix"))

    results = extract_output_data(tmp_path / "outputs/corrupt-mix" / RESULTS_CSV_PATH)
    errors = extract_output_data(tmp_path / "outputs/corrupt-mix" / ERRORS_CSV_PATH)
    assert "good.jpg" in set(results["file_id"])
    assert "bad.jpg" in set(errors["file_id"])


def test_read_image_util_rejects_corrupt_bytes(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not-an-image")
    with pytest.raises(ImageReadError):
        ImageUtils.read_image_util(bad, CONFIG_DEFAULTS)
