# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.tests.architecture.new_symbols import extract_symbols
from src.tests.architecture.rename_batch import RenameRequest, plan_batch_rename

LIBRARY_SOURCE = """__all__ = ["load_sheet_file"]


def load_sheet_file(path_text):
    \"\"\"Docs may mention load_sheet_file freely.\"\"\"
    return path_text.strip()
"""
CALLER_SOURCE = """from library import load_sheet_file

name = load_sheet_file(path_text=" a ")
"""
UNRELATED_SOURCE = """def count_words(path_text):
    return len(path_text)


count_words(path_text="b")
"""


def request_for(files, qualified_name, *candidate_names) -> RenameRequest:
    symbols = extract_symbols(files["library.py"], "library.py")
    symbol = next(s for s in symbols if s.qualified_name == qualified_name)
    return RenameRequest(symbol, candidate_names)


def rename(files, qualified_name, *candidate_names):
    request = request_for(files, qualified_name, *candidate_names)
    return plan_batch_rename(files, [request])


def test_parameter_rename_stays_with_its_own_function() -> None:
    files = {
        "library.py": LIBRARY_SOURCE,
        "caller.py": CALLER_SOURCE,
        "other.py": UNRELATED_SOURCE,
    }

    plan = rename(files, "load_sheet_file.path_text", "sheet_path")

    assert not plan.refused
    assert "def load_sheet_file(sheet_path):" in plan.files["library.py"]
    assert "return sheet_path.strip()" in plan.files["library.py"]
    assert "load_sheet_file(sheet_path=" in plan.files["caller.py"]
    assert "other.py" not in plan.files


def test_function_rename_follows_imports_exports_and_hand_written_ts() -> None:
    files = {
        "library.py": LIBRARY_SOURCE,
        "caller.py": CALLER_SOURCE,
        "ts/port_modules.json": '{"replay": ["load_sheet_file"]}',
        "ts/src/app.ts": 'import { load_sheet_file } from "./library.gen";\n',
        "ts/src/library.gen.ts": "export function load_sheet_file() {}\n",
        "page.js": "load_sheet_file();\n",
    }

    plan = rename(files, "load_sheet_file", "read_sheet_file")

    assert '__all__ = ["read_sheet_file"]' in plan.files["library.py"]
    assert "from library import read_sheet_file" in plan.files["caller.py"]
    assert plan.files["ts/port_modules.json"] == '{"replay": ["read_sheet_file"]}'
    assert "read_sheet_file" in plan.files["ts/src/app.ts"]
    assert "ts/src/library.gen.ts" not in plan.files
    # A docstring mention is left for a person to reword
    expected_paths = ["library.py", "page.js", "ts/src/library.gen.ts"]
    assert plan.remaining_mentions == {"load_sheet_file": expected_paths}


def test_next_candidate_is_used_when_the_first_collides() -> None:
    files = {"library.py": LIBRARY_SOURCE + "\n\ndef read_file():\n    pass\n"}

    plan = rename(files, "load_sheet_file", "read_file", "read_sheet_file")

    assert [new_name for _request, new_name in plan.applied] == ["read_sheet_file"]


@pytest.mark.parametrize(
    ("qualified_name", "extra_files", "problem"),
    [
        (
            "load_sheet_file.path_text",
            {"other.py": "def load_sheet_file():\n    pass\n"},
            "defined 2 times",
        ),
        (
            "load_sheet_file.path_text",
            {"other.py": "submit(load_sheet_file, path_text=1)\n"},
            "passed on",
        ),
        ("load_sheet_file", {"other.py": "key = 'load_sheet_file'\n"}, "string"),
        ("load_sheet_file", {"other.py": "load_sheet_file = 1\n"}, "another"),
        (
            "load_sheet_file",
            {"other.py": "def load_sheet_file():\n    pass\n"},
            "defined 2 times",
        ),
        (
            "load_sheet_file",
            {"caller.py": "fresh_name = 1\n" + CALLER_SOURCE},
            "already used",
        ),
    ],
)
def test_unsafe_renames_are_refused_without_edits(
    qualified_name, extra_files, problem
) -> None:
    files = {"library.py": LIBRARY_SOURCE} | extra_files

    plan = rename(files, qualified_name, "fresh_name")

    assert not plan.files
    assert problem in plan.refused[0][1]


def test_candidate_that_breaks_the_naming_rules_is_skipped() -> None:
    source = "class SheetTrace:\n    def mark_point(self):\n        pass\n"
    files = {"library.py": source}

    plan = rename(files, "SheetTrace.mark_point", "jot_point", "add_point")

    assert [new_name for _request, new_name in plan.applied] == ["add_point"]


def test_constant_that_nothing_imports_stays_in_its_module() -> None:
    files = {"library.py": "SHEET = 1\nprint(SHEET)\n", "other.py": "SHEET = 2\n"}

    plan = rename(files, "SHEET", "SHEET_COUNT")

    assert list(plan.files) == ["library.py"]


@pytest.mark.parametrize(
    ("library_source", "other_source", "qualified_name"),
    [
        ("SHEET = 1\n", "SHEET = 2\nfrom library import SHEET\n", "SHEET"),
        (
            "class SheetRun:\n    def __init__(self):\n        self.total = 0\n",
            "class FileRun:\n    total: int = 0\n",
            "SheetRun.total",
        ),
    ],
)
def test_name_declared_by_two_owners_is_not_renamed_everywhere(
    library_source, other_source, qualified_name
) -> None:
    files = {"library.py": library_source, "other.py": other_source}

    plan = rename(files, qualified_name, "sheet_total")

    assert not plan.files
    assert "declared 2 times" in plan.refused[0][1]


def test_parameter_and_its_function_rename_in_one_batch() -> None:
    files = {"library.py": LIBRARY_SOURCE, "caller.py": CALLER_SOURCE}
    requests = [
        request_for(files, "load_sheet_file", "read_sheet_file"),
        request_for(files, "load_sheet_file.path_text", "sheet_path"),
    ]

    plan = plan_batch_rename(files, requests)

    assert 'read_sheet_file(sheet_path=" a ")' in plan.files["caller.py"]
