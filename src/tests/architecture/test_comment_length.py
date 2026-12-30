# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.tests.architecture.comment_length import find_new_long_comments
from src.tests.architecture.new_symbols import SourceChange

PYTHON_WITH_LONG_COMMENT = "# one\n# two\n# three\nvalue = 1\n"


def find_long_comment_lines(
    head: str, base: str = "", path: str = "src/module.py"
) -> list[int]:
    changes = [SourceChange(path, base, head)]
    return [comment.line for comment in find_new_long_comments(changes)]


@pytest.mark.parametrize(
    ("path", "source", "lines"),
    [
        ("src/module.py", PYTHON_WITH_LONG_COMMENT, [1]),
        ("src/module.py", "# one\n# two\nvalue = 1\n", []),
        ("src/module.py", 'TEXT = """\n# one\n# two\n# three\n"""\n', []),
        ("src/module.py", "# Copyright x\n# SPDX y\n# noqa: A1\nvalue = 1\n", []),
        ("ts/src/a.ts", "const a = 1;\n// one\n// two\n// three\n", [2]),
        ("ts/src/a.ts", "/**\n * one\n * two\n */\nconst a = 1;\n", []),
        ("ts/src/a.ts", "/**\n * one\n * two\n * three\n */\nconst a = 1;\n", [2]),
        ("ts/src/a.ts", "// one\n// two\n// eslint-disable-next-line\n", []),
    ],
)
def test_comment_blocks_over_two_lines_are_found(
    path: str, source: str, lines: list[int]
) -> None:
    assert find_long_comment_lines(source, path=path) == lines


def test_an_untouched_long_comment_is_not_reported_again() -> None:
    assert (
        find_long_comment_lines(
            "import os\n" + PYTHON_WITH_LONG_COMMENT, base=PYTHON_WITH_LONG_COMMENT
        )
        == []
    )


def test_an_edited_long_comment_is_reported() -> None:
    edited = PYTHON_WITH_LONG_COMMENT.replace("two", "2")
    assert find_long_comment_lines(edited, base=PYTHON_WITH_LONG_COMMENT) == [1]


def test_a_second_copy_of_a_long_comment_is_reported() -> None:
    assert find_long_comment_lines(
        PYTHON_WITH_LONG_COMMENT * 2, base=PYTHON_WITH_LONG_COMMENT
    ) == [5]
