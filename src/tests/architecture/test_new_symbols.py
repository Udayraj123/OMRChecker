# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from src.tests.architecture.new_symbols import (
    SourceChange,
    extract_symbols,
    find_new_symbols,
    read_changes,
    read_usages,
)

if TYPE_CHECKING:
    from pathlib import Path

SAMPLE_MODULE_SOURCE = """\
from typing import override

MAX_PAGE_COUNT = 3
logger = object()


class PageReader:
    page_count: int

    def __init__(self, input_path):
        self.input_path = input_path
        local_total = 0

    def read_page(self, page_index, *extra_pages, strict=False, **read_options):
        self.input_path = None

    @override
    def run_pass(self, sheet):
        pass


def test_reads_page(tmp_path):
    pass
"""


def qualified_names(symbols: list) -> set[tuple[str, str]]:
    return {(symbol.kind, symbol.qualified_name) for symbol in symbols}


def find_new_symbol_keys(*changes: SourceChange) -> set[tuple[str, str]]:
    return qualified_names(find_new_symbols(list(changes)))


def test_extracts_scoped_kinds_and_skips_exempt_names() -> None:
    assert qualified_names(extract_symbols(SAMPLE_MODULE_SOURCE, "module.py")) == {
        ("constant", "MAX_PAGE_COUNT"),
        ("class", "PageReader"),
        ("attribute", "PageReader.page_count"),
        ("parameter", "PageReader.__init__.input_path"),
        ("attribute", "PageReader.input_path"),
        ("function", "PageReader.read_page"),
        ("parameter", "PageReader.read_page.page_index"),
        ("parameter", "PageReader.read_page.extra_pages"),
        ("parameter", "PageReader.read_page.strict"),
        ("parameter", "PageReader.read_page.read_options"),
    }


def test_context_is_the_source_around_the_definition() -> None:
    by_name = {
        s.qualified_name: s for s in extract_symbols(SAMPLE_MODULE_SOURCE, "module.py")
    }
    assert "def read_page(self, page_index" in by_name["PageReader.read_page"].context


def test_reformatted_and_moved_code_is_not_new() -> None:
    before = "def load_sheet(sheet_path):\n    pass\n"
    after = "\n\nimport os\n\ndef load_sheet(\n    sheet_path,\n):\n    pass\n"
    assert find_new_symbol_keys(SourceChange("a.py", before, after)) == set()
    assert (
        find_new_symbol_keys(
            SourceChange("a.py", before, ""), SourceChange("b.py", "", after)
        )
        == set()
    )


def test_renamed_function_reports_only_the_new_function_name() -> None:
    before = "def load_sheet(sheet_path):\n    pass\n"
    after = "def read_sheet(sheet_path):\n    pass\n"
    assert find_new_symbol_keys(SourceChange("a.py", before, after)) == {
        ("function", "read_sheet")
    }


def test_a_removed_symbol_excuses_only_one_addition() -> None:
    before = "def load_sheet(data):\n    pass\n"
    after = "def load_sheet():\n    pass\n"
    added = "def read_key(data):\n    pass\ndef read_marks(data):\n    pass\n"
    found = find_new_symbols(
        [SourceChange("a.py", before, after), SourceChange("b.py", "", added)]
    )
    assert [s.name for s in found].count("data") == 1


def test_reads_staged_content_and_follows_file_renames(tmp_path: Path) -> None:
    def git(*arguments: str) -> None:
        subprocess.run(  # noqa: S603
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *arguments],  # noqa: S607
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    body = "def load_sheet(sheet_path):\n    return sheet_path\n"
    (tmp_path / "old.py").write_text(body, encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "--no-verify", "-m", "base")
    git("mv", "old.py", "new.py")
    (tmp_path / "new.py").write_text(body + "PAGE_LIMIT = 2\n", encoding="utf-8")
    git("add", ".")
    (tmp_path / "new.py").write_text(body + "UNSTAGED_LIMIT = 2\n", encoding="utf-8")

    found = find_new_symbols(read_changes(tmp_path))

    assert [symbol.name for symbol in found] == ["PAGE_LIMIT"]


def test_reads_committed_changes_since_a_base_commit(tmp_path: Path) -> None:
    def git(*arguments: str) -> None:
        subprocess.run(  # noqa: S603
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *arguments],  # noqa: S607
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "a.py").write_text("PAGE_LIMIT = 2\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "--no-verify", "-m", "base")
    git("tag", "base")
    (tmp_path / "a.py").write_text("PAGE_LIMIT = 2\nROW_LIMIT = 3\n", encoding="utf-8")
    git("commit", "-q", "--no-verify", "-a", "-m", "skips the commit hook")
    (tmp_path / "a.py").write_text("STAGED_LIMIT = 4\n", encoding="utf-8")
    git("add", ".")

    found = find_new_symbols(read_changes(tmp_path, base_ref="base"))

    assert [symbol.name for symbol in found] == ["ROW_LIMIT"]


def test_usages_come_from_other_staged_lines(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)  # noqa: S607
    (tmp_path / "a.py").write_text("PAGE_LIMIT = 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text(
        "from a import PAGE_LIMIT\nPAGE_LIMITS = 1\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)  # noqa: S607
    symbol = extract_symbols("PAGE_LIMIT = 2\n", "a.py")[0]

    assert read_usages(tmp_path, symbol) == ["b.py:1: from a import PAGE_LIMIT"]


def test_fixture_references_are_not_new_names() -> None:
    source = (
        "def test_loading(repository, tmp_path):\n    pass\n\n"
        "def build_sheet(monkeypatch, sheet_path):\n    pass\n"
    )
    names = [symbol.name for symbol in extract_symbols(source, "test_loader.py")]
    assert names == ["build_sheet", "sheet_path"]
