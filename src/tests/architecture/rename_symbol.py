# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Renames a new symbol, only when a token-level rename cannot change behaviour."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from typing import TYPE_CHECKING

from src.tests.architecture.new_symbols import extract_symbols, run_git

if TYPE_CHECKING:
    from pathlib import Path

    from src.tests.architecture.new_symbols import Symbol

STRING_TOKEN_NAMES = frozenset({"STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE"})


def _read_tokens(source: str) -> list[tokenize.TokenInfo]:
    return list(tokenize.generate_tokens(io.StringIO(source).readline))


def _find_name_tokens(source: str, name: str) -> list[tokenize.TokenInfo]:
    return [
        token
        for token in _read_tokens(source)
        if token.type == tokenize.NAME and token.string == name
    ]


def _called_name(call: ast.Call) -> str:
    function = call.func
    if isinstance(function, ast.Attribute):
        return function.attr
    return function.id if isinstance(function, ast.Name) else ""


def _imports_name(tree: ast.Module, name: str) -> bool:
    return any(
        alias.name == name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    )


def _check_usage_is_ours(path: str, source: str, symbol: Symbol) -> None:
    tree = ast.parse(source)
    owners = symbol.qualified_name.split(".")[:-1]
    own_receivers = {"self", "cls", *owners}
    callee_names = set(owners[-2:] if owners[-1:] == ["__init__"] else owners[-1:])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == symbol.name:
            receiver = getattr(node.value, "id", None)
            if symbol.kind == "parameter" or receiver not in own_receivers:
                message = f"{path}:{node.lineno} reads it as an attribute"
                raise ValueError(message)
        if symbol.kind == "parameter" and isinstance(node, ast.Call):
            keywords = {keyword.arg for keyword in node.keywords}
            if symbol.name in keywords and _called_name(node) not in callee_names:
                message = f"{path}:{node.lineno} passes a keyword to another call"
                raise ValueError(message)
    if path == symbol.path:
        return
    if symbol.kind in {"parameter", "attribute"}:
        message = f"{symbol.kind} is also used in other files, such as {path}"
        raise ValueError(message)
    if not _imports_name(tree, symbol.name):
        message = f"{path} uses the word without importing it"
        raise ValueError(message)


def _replace_name(source: str, old_name: str, new_name: str) -> str:
    lines = source.split("\n")
    for token in reversed(_find_name_tokens(source, old_name)):
        row, column = token.start
        line = lines[row - 1]
        lines[row - 1] = line[:column] + new_name + line[column + len(old_name) :]
    return "\n".join(lines)


def plan_rename(files: dict[str, str], symbol: Symbol, new_name: str) -> dict[str, str]:
    """New contents of every file to change, or ``ValueError`` saying why not."""
    old_name = symbol.name
    if not new_name.isidentifier():
        message = f"{new_name!r} is not an identifier"
        raise ValueError(message)
    old_word = re.compile(rf"\b{re.escape(old_name)}\b")
    mentions = {path: text for path, text in files.items() if old_word.search(text)}
    definition_count = 0
    for path, source in mentions.items():
        if not path.endswith(".py"):
            message = f"the word appears outside Python, in {path}"
            raise ValueError(message)
        definition_count += sum(
            found.name == old_name for found in extract_symbols(source, path)
        )
    if definition_count > 1:
        message = f"{old_name} is defined twice or more"
        raise ValueError(message)
    renamed: dict[str, str] = {}
    for path, source in mentions.items():
        for token in _read_tokens(source):
            if tokenize.tok_name[token.type] in STRING_TOKEN_NAMES and old_word.search(
                token.string
            ):
                message = f"{path}:{token.start[0]} mentions it in a string"
                raise ValueError(message)
        if not _find_name_tokens(source, old_name):
            continue
        if _find_name_tokens(source, new_name):
            message = f"{new_name} is already used in {path}"
            raise ValueError(message)
        _check_usage_is_ours(path, source, symbol)
        renamed[path] = _replace_name(source, old_name, new_name)
    return renamed


def read_tracked_files(root: Path, name: str) -> dict[str, str]:
    """Tracked files that hold ``name`` as a word; prose under docs/ is left out."""
    contents: dict[str, str] = {}
    for path in filter(None, run_git(root, "ls-files", "-z").split("\0")):
        if path.startswith("docs/") or path.endswith(".md"):
            continue
        try:
            text = (root / path).read_text(encoding="utf-8")
        except UnicodeDecodeError, FileNotFoundError:
            continue
        if re.search(rf"\b{re.escape(name)}\b", text):
            contents[path] = text
    return contents
