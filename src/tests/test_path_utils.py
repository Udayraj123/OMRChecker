# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

from src.utils.file import PathUtils


def test_to_csv_str_normalizes_windows_separators() -> None:
    assert PathUtils.to_csv_str(r"Manual\ErrorFiles\sheet.jpg") == (
        "Manual/ErrorFiles/sheet.jpg"
    )


def test_to_csv_str_accepts_path_objects() -> None:
    assert PathUtils.to_csv_str(Path("CheckedOMRs") / "a.jpg") == "CheckedOMRs/a.jpg"
