# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Renames many names that failed the naming judge, refusing what it cannot prove safe.

Dry run by default; ``--write`` edits the working tree. Always run the tests after.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from src.tests.architecture import naming_judge
from src.tests.architecture.conventions import collect_naming_violations_from_source
from src.tests.architecture.new_symbols import (
    Symbol,
    find_new_symbols,
    read_changes,
    run_git,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# Data files that name Python functions as quoted strings
NAME_LIST_FILES = frozenset({"ts/port_modules.json"})
TYPESCRIPT_SUFFIXES = (".ts", ".mjs")
DEFINITION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass(frozen=True)
class RenameRequest:
    symbol: Symbol
    candidate_names: tuple[str, ...]


@dataclass
class RenamePlan:
    files: dict[str, str] = field(default_factory=dict)
    applied: list[tuple[RenameRequest, str]] = field(default_factory=list)
    refused: list[tuple[RenameRequest, str]] = field(default_factory=list)
    remaining_mentions: dict[str, list[str]] = field(default_factory=dict)


class _Sources:
    """Current text of every file, with parsed Python cached until it changes."""

    def __init__(self, files: dict[str, str]) -> None:
        self.texts = dict(files)
        self.trees: dict[str, ast.Module] = {}

    def python_paths(self) -> list[str]:
        return [path for path in self.texts if path.endswith(".py")]

    def tree(self, path: str) -> ast.Module:
        if path not in self.trees:
            self.trees[path] = ast.parse(self.texts[path])
        return self.trees[path]

    def nodes(self, path: str) -> Iterator[ast.AST]:
        return ast.walk(self.tree(path))

    def update(self, changed_texts: dict[str, str]) -> None:
        self.texts.update(changed_texts)
        for path in changed_texts:
            self.trees.pop(path, None)


def _replace_at(source: str, positions: list, old_name: str, new_name: str) -> str:
    """Replaces ``old_name`` at (line, UTF-8 byte column) positions."""
    lines = source.encode().split(b"\n")
    for row, column in sorted(set(positions), reverse=True):
        line = lines[row - 1]
        lines[row - 1] = (
            line[:column] + new_name.encode() + line[column:][len(old_name) :]
        )
    return b"\n".join(lines).decode()


def _definition_count(sources: _Sources, name: str) -> int:
    return sum(
        isinstance(node, DEFINITION_NODES) and node.name == name
        for path in sources.python_paths()
        for node in sources.nodes(path)
    )


def _find_owner(tree: ast.Module, owner_names: list[str]) -> ast.AST:
    node: ast.AST = tree
    for owner_name in owner_names:
        found = next(
            (
                child
                for child in ast.walk(node)
                if child is not node
                and isinstance(child, DEFINITION_NODES)
                and child.name == owner_name
            ),
            None,
        )
        if found is None:
            message = f"{'.'.join(owner_names)} is not defined any more"
            raise ValueError(message)
        node = found
    return node


def _called_name(call: ast.Call) -> str:
    return getattr(call.func, "attr", getattr(call.func, "id", ""))


def _keyword_positions(
    sources: _Sources, callee_name: str, old_name: str, new_name: str
) -> dict[str, list]:
    positions: dict[str, list] = {}
    for path in sources.python_paths():
        for node in sources.nodes(path):
            if not isinstance(node, ast.Call):
                continue
            keywords = {keyword.arg: keyword for keyword in node.keywords}
            if old_name not in keywords:
                continue
            passed_names = {getattr(argument, "id", "") for argument in node.args}
            if callee_name in passed_names:
                message = f"{path}:{node.lineno} has {callee_name} passed on with it"
                raise ValueError(message)
            if _called_name(node) != callee_name:
                continue
            if new_name in keywords:
                message = f"{new_name} is already used in {path}:{node.lineno}"
                raise ValueError(message)
            keyword = keywords[old_name]
            positions.setdefault(path, []).append((keyword.lineno, keyword.col_offset))
    return positions


def _plan_parameter(sources: _Sources, symbol: Symbol, new_name: str) -> dict:
    owner_names = symbol.qualified_name.split(".")[:-1]
    function = _find_owner(sources.tree(symbol.path), owner_names)
    callee_name = owner_names[-2 if owner_names[-1] == "__init__" else -1]
    if (count := _definition_count(sources, callee_name)) > 1:
        message = f"{callee_name} is defined {count} times, so calls are ambiguous"
        raise ValueError(message)
    nodes = list(ast.walk(function))
    bound_names = {node.arg for node in nodes if isinstance(node, ast.arg)}
    bound_names |= {node.id for node in nodes if isinstance(node, ast.Name)}
    if new_name in bound_names:
        message = f"{new_name} is already used inside {callee_name}"
        raise ValueError(message)
    positions = _keyword_positions(sources, callee_name, symbol.name, new_name)
    positions.setdefault(symbol.path, []).extend(
        (node.lineno, node.col_offset)
        for node in nodes
        if (isinstance(node, ast.Name) and node.id == symbol.name)
        or (isinstance(node, ast.arg) and node.arg == symbol.name)
    )
    return {
        path: _replace_at(sources.texts[path], found, symbol.name, new_name)
        for path, found in positions.items()
    }


def _find_export_positions(tree: ast.Module) -> set[tuple[int, int]]:
    """Positions of the strings listed in ``__all__``."""
    return {
        (item.lineno, item.col_offset)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", "") == "__all__" for target in node.targets)
        for item in ast.walk(node.value)
        if isinstance(item, ast.Constant)
    }


def _name_positions(
    sources: _Sources, path: str, old_name: str, new_name: str
) -> list[tuple[int, int]]:
    source = sources.texts[path]
    lines = source.split("\n")
    exported = _find_export_positions(sources.tree(path))
    positions: list[tuple[int, int]] = []
    uses_new_name = False
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        row, column = token.start
        offset = len(lines[row - 1][:column].encode())
        if token.type == tokenize.NAME:
            uses_new_name |= token.string == new_name
            if token.string == old_name:
                positions.append((row, offset))
        elif token.type == tokenize.STRING and token.string[1:-1] == old_name:
            if (row, offset) not in exported:
                message = f"{path}:{row} has it as a string, perhaps a key"
                raise ValueError(message)
            positions.append((row, offset + 1))
    if positions and uses_new_name:
        message = f"{new_name} is already used in {path}"
        raise ValueError(message)
    return positions


def _refuse_binding(path: str, line_number: int, name: str) -> None:
    message = f"{path}:{line_number} binds another {name}"
    raise ValueError(message)


def _check_no_other_binding(sources: _Sources, symbol: Symbol) -> None:
    """A repo-wide rename must not catch an unrelated local or parameter."""
    for path in sources.python_paths():
        for node in sources.nodes(path):
            if isinstance(node, ast.arg) and node.arg == symbol.name:
                _refuse_binding(path, node.lineno, symbol.name)
            if (
                isinstance(node, ast.Name)
                and node.id == symbol.name
                and isinstance(node.ctx, ast.Store)
                and symbol.kind not in {"constant", "attribute"}
            ):
                _refuse_binding(path, node.lineno, symbol.name)


def _assigned_names(node: ast.AST) -> set[str]:
    """Names a single statement declares, including ``self.name`` targets."""
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return set()
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return {getattr(target, "id", getattr(target, "attr", "")) for target in targets}


def _count_declarations(sources: _Sources, symbol: Symbol) -> int:
    """Modules declaring a constant, or classes declaring an attribute."""
    count = 0
    for path in sources.python_paths():
        if symbol.kind == "constant":
            body = sources.tree(path).body
            count += any(symbol.name in _assigned_names(node) for node in body)
            continue
        for owner in sources.nodes(path):
            if isinstance(owner, ast.ClassDef):
                count += any(
                    symbol.name in _assigned_names(node) for node in ast.walk(owner)
                )
    return count


def _is_used_outside_its_module(sources: _Sources, symbol: Symbol) -> bool:
    return any(
        (isinstance(node, ast.alias) and node.name == symbol.name)
        or (isinstance(node, ast.Attribute) and node.attr == symbol.name)
        for path in sources.python_paths()
        for node in sources.nodes(path)
    )


def _find_paths_to_rename(sources: _Sources, symbol: Symbol) -> list[str]:
    if symbol.kind not in {"constant", "attribute"}:
        return list(sources.texts)
    if symbol.kind == "constant" and not _is_used_outside_its_module(sources, symbol):
        return [symbol.path]
    if (count := _count_declarations(sources, symbol)) > 1:
        message = f"{symbol.name} is declared {count} times"
        raise ValueError(message)
    return list(sources.texts)


def _is_hand_written_typescript(path: str) -> bool:
    return (
        path.startswith("ts/")
        and path.endswith(TYPESCRIPT_SUFFIXES)
        and ".gen." not in path
        and not path.startswith("ts/wasm/")
    )


def _plan_repo_wide_rename(sources: _Sources, symbol: Symbol, new_name: str) -> dict:
    if (count := _definition_count(sources, symbol.name)) > 1:
        message = f"{symbol.name} is defined {count} times"
        raise ValueError(message)
    _check_no_other_binding(sources, symbol)
    old_word = re.compile(rf"\b{re.escape(symbol.name)}\b")
    changed: dict[str, str] = {}
    for path in _find_paths_to_rename(sources, symbol):
        source = sources.texts[path]
        if not old_word.search(source):
            continue
        if path.endswith(".py"):
            positions = _name_positions(sources, path, symbol.name, new_name)
            if positions:
                changed[path] = _replace_at(source, positions, symbol.name, new_name)
        elif path in NAME_LIST_FILES:
            changed[path] = source.replace(f'"{symbol.name}"', f'"{new_name}"')
        # Only snake_case names are specific enough to replace in TypeScript
        elif _is_hand_written_typescript(path) and "_" in symbol.name:
            changed[path] = old_word.sub(new_name, source)
    return changed


def _check_naming_rules(sources: _Sources, changed: dict[str, str]) -> None:
    """The repository's verb and word-count rules outrank a suggested name."""
    for path, text in changed.items():
        if not path.endswith(".py") or "tests" in Path(path).parts:
            continue
        before = collect_naming_violations_from_source(
            sources.texts[path], source_label=path
        )
        after = collect_naming_violations_from_source(text, source_label=path)
        if added := set(after) - set(before):
            message = min(added)
            raise ValueError(message)


def _plan_one(sources: _Sources, request: RenameRequest) -> tuple[str, dict]:
    plan_kind = (
        _plan_parameter
        if request.symbol.kind == "parameter"
        else _plan_repo_wide_rename
    )
    problems: list[str] = []
    for new_name in request.candidate_names:
        if not new_name.isidentifier():
            problems.append(f"{new_name!r} is not an identifier")
            continue
        try:
            changed = plan_kind(sources, request.symbol, new_name)
            _check_naming_rules(sources, changed)
        except ValueError as refusal:
            problems.append(str(refusal))
        else:
            return new_name, changed
    raise ValueError("; ".join(dict.fromkeys(problems)) or "no candidate name")


def plan_batch_rename(
    files: dict[str, str], requests: list[RenameRequest]
) -> RenamePlan:
    sources = _Sources(files)
    plan = RenamePlan()
    # Parameters go first, while their functions still have the old names
    for request in sorted(requests, key=lambda item: item.symbol.kind != "parameter"):
        try:
            new_name, changed = _plan_one(sources, request)
        except ValueError as refusal:
            plan.refused.append((request, str(refusal)))
            continue
        sources.update(changed)
        plan.applied.append((request, new_name))
    plan.files = {
        path: text for path, text in sources.texts.items() if text != files[path]
    }
    for request, _new_name in plan.applied:
        if request.symbol.kind == "parameter":
            continue
        old_word = re.compile(rf"\b{re.escape(request.symbol.name)}\b")
        mentioning = sorted(
            path for path, text in sources.texts.items() if old_word.search(text)
        )
        if mentioning:
            plan.remaining_mentions[request.symbol.name] = mentioning
    return plan


def read_source_files(root: Path) -> dict[str, str]:
    """Tracked text files; prose and lock files are left out."""
    contents: dict[str, str] = {}
    for path in filter(None, run_git(root, "ls-files", "-z").split("\0")):
        if path.startswith("docs/") or path.endswith((".md", "lock.json", ".lock")):
            continue
        try:
            contents[path] = (root / path).read_text(encoding="utf-8")
        except UnicodeDecodeError, FileNotFoundError:
            continue
    return contents


def build_failed_name_requests(
    root: Path, base_ref: str | None, chosen_names: dict[str, str]
) -> list[RenameRequest]:
    """Python names that failed the judge, with its suggestions or the chosen name."""
    symbols = [
        symbol
        for symbol in find_new_symbols(read_changes(root, base_ref))
        if symbol.path.endswith(".py")
    ]
    saved = naming_judge.read_verdicts(root / naming_judge.LEDGER_PATH)
    verdicts = naming_judge.carry_over_verdicts(symbols, saved, root)
    requests = []
    for symbol, _problem in naming_judge.check_symbols(symbols, verdicts).failures:
        verdict = verdicts.get(naming_judge.verdict_key(symbol), {})
        chosen = chosen_names.get(symbol.qualified_name)
        candidates = (chosen,) if chosen else tuple(verdict.get("suggestions", ()))
        requests.append(RenameRequest(symbol, candidates))
    return requests


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="names committed since this ref, else staged")
    parser.add_argument(
        "--use", action="append", default=[], metavar="QUALIFIED_NAME=NEW_NAME"
    )
    parser.add_argument("--skip", action="append", default=[], metavar="QUALIFIED_NAME")
    parser.add_argument("--write", action="store_true")
    options = parser.parse_args(arguments)

    root = Path.cwd()
    chosen_names = dict(choice.split("=", 1) for choice in options.use)
    requests = [
        request
        for request in build_failed_name_requests(root, options.base, chosen_names)
        if request.symbol.qualified_name not in options.skip
    ]
    plan = plan_batch_rename(read_source_files(root), requests)
    for request, new_name in plan.applied:
        sys.stdout.write(f"rename {request.symbol.qualified_name} -> {new_name}\n")
    for request, problem in plan.refused:
        sys.stdout.write(f"REFUSED {request.symbol.qualified_name}: {problem}\n")
    for old_name, paths in plan.remaining_mentions.items():
        sys.stdout.write(f"LEFTOVER {old_name}: {', '.join(paths)}\n")
    counts = Counter(applied=len(plan.applied), refused=len(plan.refused))
    sys.stdout.write(f"{dict(counts)}, {len(plan.files)} files\n")
    if not options.write:
        sys.stdout.write("Dry run; pass --write to edit the files.\n")
        return 0
    for path, text in plan.files.items():
        (root / path).write_text(text, encoding="utf-8")
    sys.stdout.write(
        "Now run: ruff check --fix, ruff format, pytest, and in ts/ "
        "`npm run generate && npm test`.\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
