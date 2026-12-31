# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from src.entry import collect_omr_files
from src.utils.folder_plan import (
    csv_row_line,
    folder_action,
    folder_is_empty,
    interactive_results_file_name,
    is_omr_image_name,
    manual_file_name,
    omr_file_names,
    results_file_name,
    score_cell,
    sheet_destination,
    sheet_header,
    sheet_row,
    subfolder_names,
    template_inherited,
    upsert_sheet_row,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("sheet.png", True),
        ("SHEET.PNG", True),
        ("scan.JpEg", True),
        ("scan.jpg", True),
        ("notes.txt", False),
        ("scan.pdf", False),
        ("png", False),
    ],
)
def test_image_names_match_case_insensitively(
    file_name: str,
    expected: bool,  # noqa: FBT001
) -> None:
    assert is_omr_image_name(file_name) is expected


def test_omr_file_names_are_sorted_and_respect_include_pdf() -> None:
    names = ["b.jpg", "A.PNG", "c.pdf", "readme.md", "a.jpeg"]

    assert omr_file_names(names, include_pdf=False) == ["A.PNG", "a.jpeg", "b.jpg"]
    assert omr_file_names(names, include_pdf=True) == [
        "A.PNG",
        "a.jpeg",
        "b.jpg",
        "c.pdf",
    ]


@pytest.mark.parametrize(
    ("no_marker", "identifier", "multi", "filter_out", "expected"),
    [
        (True, False, False, False, "Errors"),
        (True, True, True, True, "Errors"),
        (False, True, False, False, "MultiMarked"),
        (False, False, True, True, "MultiMarked"),
        (False, False, True, False, "Results"),
        (False, False, False, True, "Results"),
        (False, False, False, False, "Results"),
    ],
)
def test_sheet_destination_routing_table(
    no_marker: bool,  # noqa: FBT001
    identifier: bool,  # noqa: FBT001
    multi: bool,  # noqa: FBT001
    filter_out: bool,  # noqa: FBT001
    expected: str,
) -> None:
    assert sheet_destination(no_marker, identifier, multi, filter_out) == expected


def test_collect_omr_files_keeps_images_and_pdfs_in_sorted_order(
    tmp_path: Path,
) -> None:
    for name in ["zeta.JPG", "alpha.png", "mid.pdf", "notes.txt", "beta.jpeg"]:
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "subdir.png").mkdir()

    collected = collect_omr_files(tmp_path)

    assert [path.name for path in collected] == [
        "alpha.png",
        "beta.jpeg",
        "mid.pdf",
        "zeta.JPG",
    ]


def test_subfolder_names_are_sorted() -> None:
    assert subfolder_names(["zeta", "Alpha", "beta"]) == ["Alpha", "beta", "zeta"]


@pytest.mark.parametrize(
    "values",
    [
        ["sheet.png", "/in/sheet.png", "/out/sheet.png", "3.5", "A", "B"],
        ['say "hi"', "a,b", "line\nbreak", "", "NA"],
        ["ünïcode.jpg", "x", "y", "0", "ABCD"],
    ],
)
def test_csv_row_line_matches_pandas_quoting(values: list[str]) -> None:
    frame = pd.DataFrame([values], dtype=str)
    expected = frame.to_csv(
        header=False, index=False, quoting=csv.QUOTE_NONNUMERIC, lineterminator="\n"
    )

    assert csv_row_line(values) == expected


def test_output_file_names_match_directory_handler() -> None:
    assert results_file_name("09AM") == "Results_09AM.csv"
    assert interactive_results_file_name() == "Results.csv"
    assert manual_file_name("MultiMarked") == "MultiMarkedFiles.csv"
    assert manual_file_name("Errors") == "ErrorFiles.csv"


def test_upsert_sheet_row_replaces_by_file_id() -> None:
    rows = [
        sheet_row("a.jpg", "/in/a.jpg", "/out/a.jpg", "1", ["A"]),
        sheet_row("b.jpg", "/in/b.jpg", "/out/b.jpg", "2", ["B"]),
    ]
    updated = upsert_sheet_row(
        rows,
        sheet_row("a.jpg", "/in/a.jpg", "/out/a2.jpg", "3", ["C"]),
    )
    assert updated[0][3] == "3"
    assert updated[0][4] == "C"
    assert updated[1][0] == "b.jpg"
    assert len(updated) == 2


def test_upsert_sheet_row_appends_new_file_id() -> None:
    rows = [sheet_row("a.jpg", "/in/a.jpg", "/out/a.jpg", "1", ["A"])]
    updated = upsert_sheet_row(
        rows,
        sheet_row("b.jpg", "/in/b.jpg", "/out/b.jpg", "2", ["B"]),
    )
    assert [row[0] for row in updated] == ["a.jpg", "b.jpg"]


def test_score_cell_coerces_missing_score_for_cli_csv() -> None:
    assert score_cell(None) == "0"
    assert score_cell(None, empty_as_zero=False) == ""
    assert score_cell(1.5) == "1.5"


def test_sheet_header_and_row_keep_python_column_order() -> None:
    header = sheet_header(["q1", "q2"])
    row = sheet_row("a.png", "/in/a.png", "/out/a.png", "NA", ["A", ""])

    assert header == ["file_id", "input_path", "output_path", "score", "q1", "q2"]
    assert row == ["a.png", "/in/a.png", "/out/a.png", "NA", "A", ""]


@pytest.mark.parametrize(
    ("has_sheets", "has_template", "expected"),
    [
        (False, False, "none"),
        (False, True, "none"),
        (True, True, "process"),
        (True, False, "no_template"),
    ],
)
def test_folder_action_matches_process_directory_wise(
    has_sheets: bool,  # noqa: FBT001
    has_template: bool,  # noqa: FBT001
    expected: str,
) -> None:
    assert folder_action(has_sheets, has_template) == expected


def test_folder_is_empty_only_without_sheets_or_subfolders() -> None:
    assert folder_is_empty(has_sheets=False, has_subfolders=False) is True
    assert folder_is_empty(has_sheets=False, has_subfolders=True) is False
    assert folder_is_empty(has_sheets=True, has_subfolders=False) is False


def test_template_inherits_from_the_nearest_ancestor() -> None:
    assert template_inherited(has_own_template=True, has_inherited=False) is True
    assert template_inherited(has_own_template=False, has_inherited=True) is True
    assert template_inherited(has_own_template=False, has_inherited=False) is False
