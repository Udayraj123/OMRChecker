# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Fails a change that adds or edits a comment block longer than two lines."""

from __future__ import annotations

import argparse
import io
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.tests.architecture.naming_judge import find_adoption_base
from src.tests.architecture.new_symbols import SourceChange, read_changes

MAX_COMMENT_LINES = 2
EXEMPT_LINE = re.compile(
    r"Copyright|SPDX-|^\s*(#|//|/\*+)\s*(noqa|pyright|type:|ruff:|eslint|prettier|@ts-)"
)


@dataclass(frozen=True)
class LongComment:
    path: str
    line: int
    text: str


def _python_comment_lines(source: str) -> dict[int, str]:
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return {
        token.start[0]: token.string
        for token in tokens
        if token.type == tokenize.COMMENT and not token.line[: token.start[1]].strip()
    }


def _typescript_comment_lines(source: str) -> dict[int, str]:
    comment_lines: dict[int, str] = {}
    is_in_block = False
    for number, line in enumerate(source.splitlines(), 1):
        stripped = line.strip()
        if is_in_block or stripped.startswith("/*"):
            is_in_block = "*/" not in stripped
            # The opening and closing markers alone carry no comment text.
            if stripped.strip("/* "):
                comment_lines[number] = stripped
        elif stripped.startswith("//"):
            comment_lines[number] = stripped
    return comment_lines


def _long_comments(path: str, source: str) -> list[LongComment]:
    if path.endswith(".py"):
        comment_lines = _python_comment_lines(source)
    else:
        comment_lines = _typescript_comment_lines(source)
    source_lines = source.splitlines()
    blocks: list[list[int]] = []
    previous_number = None
    for number, text in sorted(comment_lines.items()):
        if EXEMPT_LINE.search(text):
            continue
        # Only marker lines of a block comment may sit between two of its lines.
        is_joined = previous_number is not None and all(
            source_lines[gap - 1].strip() in {"*", "/*", "/**", "*/"}
            for gap in range(previous_number + 1, number)
        )
        if is_joined:
            blocks[-1].append(number)
        else:
            blocks.append([number])
        previous_number = number
    return [
        LongComment(path, block[0], "\n".join(comment_lines[n] for n in block))
        for block in blocks
        if len(block) > MAX_COMMENT_LINES
    ]


def find_new_long_comments(changes: list[SourceChange]) -> list[LongComment]:
    found: list[LongComment] = []
    for change in changes:
        if not change.head_source:
            continue
        kept = Counter(
            comment.text for comment in _long_comments(change.path, change.base_source)
        )
        for comment in _long_comments(change.path, change.head_source):
            if kept[comment.text]:
                kept[comment.text] -= 1
            else:
                found.append(comment)
    return found


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    compared = parser.add_mutually_exclusive_group()
    compared.add_argument("--base", help="check commits since this ref, not staged")
    compared.add_argument("--since-adoption", action="store_true")
    options = parser.parse_args(arguments)
    root = Path.cwd()
    base_ref = find_adoption_base(root) if options.since_adoption else options.base
    found = find_new_long_comments(read_changes(root, base_ref))
    for comment in found:
        length = len(comment.text.splitlines())
        sys.stdout.write(
            f"{comment.path}:{comment.line} comment is {length} lines, "
            f"the limit is {MAX_COMMENT_LINES}\n"
        )
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
