# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure rules for one folder run: which files are sheets, and where each row goes."""

from __future__ import annotations

from src.utils.checked_access import require_index

OMR_IMAGE_SUFFIXES = [".png", ".jpg", ".jpeg"]


def is_omr_image_name(file_name: str) -> bool:
    lowered = file_name.lower()
    # python2ts cannot translate any() over a generator, so the loop stays explicit.
    for suffix in OMR_IMAGE_SUFFIXES:  # noqa: SIM110
        if lowered.endswith(suffix):
            return True
    return False


def is_pdf_name(file_name: str) -> bool:
    return file_name.lower().endswith(".pdf")


def omr_file_names(
    file_names: list[str],
    include_pdf: bool,  # noqa: FBT001
) -> list[str]:
    selected = [
        name
        for name in file_names
        if is_omr_image_name(name) or (include_pdf and is_pdf_name(name))
    ]
    return sorted(selected, key=lambda name: name)


def sheet_destination(
    no_marker: bool,  # noqa: FBT001
    identifier_multi_marked: bool,  # noqa: FBT001
    multi_marked: bool,  # noqa: FBT001
    filter_out_multimarked: bool,  # noqa: FBT001
) -> str:
    if no_marker:
        return "Errors"
    if identifier_multi_marked or (multi_marked and filter_out_multimarked):
        return "MultiMarked"
    return "Results"


def subfolder_names(names: list[str]) -> list[str]:
    return sorted(names, key=lambda name: name)


def csv_quoted_field(value: str) -> str:
    return '"' + '""'.join(value.split('"')) + '"'


def csv_row_line(values: list[str]) -> str:
    quoted = [csv_quoted_field(value) for value in values]
    return ",".join(quoted) + "\n"


def results_file_name(hour_label: str) -> str:
    return "Results_" + hour_label + ".csv"


def interactive_results_file_name() -> str:
    """Stable Results.csv name for PWA / interactive project folders."""
    return "Results.csv"


def _row_matches(row: list[str], key: str, key_index: int) -> bool:
    return len(row) > key_index and require_index(row, key_index) == key


def _any_row_matches(rows: list[list[str]], key: str, key_index: int) -> bool:
    # python2ts cannot translate any() over a generator, so the loop stays explicit.
    for row in rows:  # noqa: SIM110
        if _row_matches(row, key, key_index):
            return True
    return False


def _replace_first_match(
    rows: list[list[str]],
    new_row: list[str],
    key: str,
    key_index: int,
) -> list[list[str]]:
    if len(rows) == 0:
        return [new_row]
    head = require_index(rows, 0)
    rest = rows[1:]
    if _row_matches(head, key, key_index):
        return [new_row, *rest]
    return [head, *_replace_first_match(rest, new_row, key, key_index)]


def upsert_sheet_row(
    rows: list[list[str]],
    new_row: list[str],
    key_index: int = 0,
) -> list[list[str]]:
    """Replace the first row with the same key, or append when the key is new."""
    if len(new_row) == 0:
        return rows[:]
    key = require_index(new_row, key_index)
    if _any_row_matches(rows, key, key_index) is False:
        return [*rows, new_row]
    return _replace_first_match(rows, new_row, key, key_index)


def score_cell(score: float | None, *, empty_as_zero: bool = True) -> str:
    """CSV score cell. CLI goldens still coerce a missing score to 0."""
    if score is None:
        if empty_as_zero:
            return "0"
        return ""
    return str(score)


def manual_file_name(sheet_name: str) -> str:
    if sheet_name == "MultiMarked":
        return "MultiMarkedFiles.csv"
    return "ErrorFiles.csv"


def explanation_file_name(sheet_name: str) -> str:
    # Python: Path.stem, which keeps a leading dot in a hidden name.
    index = sheet_name.rfind(".")
    stem = sheet_name[:index] if index > 0 else sheet_name
    return "Evaluations/" + stem + ".csv"


def sheet_header(response_columns: list[str]) -> list[str]:
    return ["file_id", "input_path", "output_path", "score", *response_columns]


def sheet_row(
    file_id: str,
    input_path: str,
    output_path: str,
    score: str,
    response: list[str],
) -> list[str]:
    return [file_id, input_path, output_path, score, *response]


def folder_action(has_sheets: bool, has_template: bool) -> str:  # noqa: FBT001
    if not has_sheets:
        return "none"
    if has_template:
        return "process"
    return "no_template"


def folder_is_empty(has_sheets: bool, has_subfolders: bool) -> bool:  # noqa: FBT001
    return not (has_sheets or has_subfolders)


def template_inherited(has_own_template: bool, has_inherited: bool) -> bool:  # noqa: FBT001
    return has_own_template or has_inherited
