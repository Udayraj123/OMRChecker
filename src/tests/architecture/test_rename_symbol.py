# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.tests.architecture.new_symbols import extract_symbols
from src.tests.architecture.rename_symbol import plan_rename

LIBRARY = """def load_it(source_path):
    return source_path.strip()
"""
CALLER = """from library import load_it

name = load_it(source_path=" a ")  # load_it
"""


def find_symbol(files: dict[str, str], name: str):
    symbols = extract_symbols(files["library.py"], "library.py")
    return next(symbol for symbol in symbols if symbol.name == name)


def test_function_is_renamed_where_it_is_imported() -> None:
    files = {"library.py": LIBRARY, "caller.py": CALLER}
    renamed = plan_rename(files, find_symbol(files, "load_it"), "load_sheet")
    assert renamed["library.py"].startswith("def load_sheet(source_path):")
    assert "from library import load_sheet\n" in renamed["caller.py"]
    assert "= load_sheet(source_path=" in renamed["caller.py"]
    assert "# load_it" in renamed["caller.py"]


def test_parameter_is_renamed_with_its_keyword_arguments() -> None:
    files = {
        "library.py": LIBRARY + '\nload_it(source_path="b")\n',
    }
    renamed = plan_rename(files, find_symbol(files, "source_path"), "sheet_path")
    assert "source_path" not in renamed["library.py"]
    assert 'load_it(sheet_path="b")' in renamed["library.py"]


@pytest.mark.parametrize(
    ("name", "extra_files", "problem"),
    [
        ("load_it", {"other.py": "def load_it():\n    pass\n"}, "defined twice"),
        ("load_it", {"other.py": "getattr(x, 'load_it')\n"}, "string"),
        ("load_it", {"other.py": "client.load_it()\n"}, "attribute"),
        ("load_it", {"other.py": "load_it = 1\n"}, "without importing"),
        ("load_it", {"caller.py": "load_sheet = 1\n" + CALLER}, "already used"),
        ("load_it", {"calls.ts": "load_it();\n"}, "outside Python"),
        ("source_path", {"caller.py": CALLER}, "other files"),
        (
            "source_path",
            {"library.py": LIBRARY + "parse(source_path=1)\n"},
            "keyword",
        ),
    ],
)
def test_unsafe_renames_are_refused(
    name: str, extra_files: dict[str, str], problem: str
) -> None:
    files = {"library.py": LIBRARY, **extra_files}
    with pytest.raises(ValueError, match=problem):
        plan_rename(files, find_symbol(files, name), "load_sheet")
