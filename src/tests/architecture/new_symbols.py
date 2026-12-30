# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Lists the new symbols in staged or committed changes, for the naming judge.

Scope and exemptions: docs/v2/naming-judge/plan.md.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import override

CONTEXT_LINES_AFTER = 8
MAX_USAGE_LINES = 5
TYPESCRIPT_ROOT = Path(__file__).resolve().parents[3] / "ts"
TYPESCRIPT_SUFFIXES = (".ts", ".mjs")
# Named by pytest, so a parameter with one of these names is only a reference.
BUILTIN_FIXTURE_NAMES = frozenset(
    {"caplog", "capsys", "monkeypatch", "request", "tmp_path", "tmp_path_factory"}
)


@dataclass(frozen=True)
class Symbol:
    kind: str
    name: str
    qualified_name: str
    path: str
    line: int
    context: str


@dataclass(frozen=True)
class SourceChange:
    path: str
    base_source: str
    head_source: str


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _is_override(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        isinstance(decorator, ast.Name) and decorator.id == "override"
        for decorator in node.decorator_list
    )


class _SymbolCollector(ast.NodeVisitor):
    def __init__(self, source: str, path: str) -> None:
        self.source_lines = source.splitlines()
        self.path = path
        self.scope_names: list[str] = []
        self.enclosing_class_names: list[str] = []
        self.found_symbols: dict[tuple[str, str], Symbol] = {}

    def add_symbol(self, kind: str, name: str, scope: list[str], line: int) -> None:
        if name == "_" or _is_dunder(name):
            return
        qualified_name = ".".join([*scope, name])
        first_line = max(line - 2, 0)
        context = "\n".join(self.source_lines[first_line : line + CONTEXT_LINES_AFTER])
        symbol = Symbol(kind, name, qualified_name, self.path, line, context)
        self.found_symbols.setdefault((kind, qualified_name), symbol)

    @override
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.add_symbol("class", node.name, self.scope_names, node.lineno)
        self.scope_names.append(node.name)
        for item in node.body:
            targets = (
                [item.target]
                if isinstance(item, ast.AnnAssign)
                else item.targets
                if isinstance(item, ast.Assign)
                else []
            )
            for target in targets:
                if isinstance(target, ast.Name):
                    self.add_symbol(
                        "attribute", target.id, self.scope_names, item.lineno
                    )
        self.enclosing_class_names.append(".".join(self.scope_names))
        self.generic_visit(node)
        self.enclosing_class_names.pop()
        self.scope_names.pop()

    @override
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.visit_function(node)

    @override
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_function(node)

    def visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        is_named_elsewhere = _is_override(node)
        is_test = node.name.startswith("test_")
        if not is_named_elsewhere and not is_test:
            self.add_symbol("function", node.name, self.scope_names, node.lineno)
        self.scope_names.append(node.name)
        # A test's parameters name fixtures and cases, which are defined elsewhere.
        if not is_named_elsewhere and not is_test:
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                arguments.vararg,
                *arguments.kwonlyargs,
                arguments.kwarg,
            ):
                if argument is not None and argument.arg not in {
                    "self",
                    "cls",
                    *BUILTIN_FIXTURE_NAMES,
                }:
                    self.add_symbol(
                        "parameter", argument.arg, self.scope_names, node.lineno
                    )
        self.generic_visit(node)
        self.scope_names.pop()

    @override
    def visit_Attribute(self, node: ast.Attribute) -> None:
        is_own_assignment = (
            isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        )
        if is_own_assignment and self.enclosing_class_names:
            owner = [self.enclosing_class_names[-1]]
            self.add_symbol("attribute", node.attr, owner, node.lineno)
        self.generic_visit(node)

    @override
    def visit_Module(self, node: ast.Module) -> None:
        for item in node.body:
            targets = (
                [item.target]
                if isinstance(item, ast.AnnAssign)
                else item.targets
                if isinstance(item, ast.Assign)
                else []
            )
            for target in targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    self.add_symbol("constant", target.id, [], item.lineno)
        self.generic_visit(node)


def is_judged_path(path: str) -> bool:
    """Python anywhere; TypeScript only if hand-written under ``ts/``."""
    if path.endswith(".py"):
        return True
    return (
        path.startswith("ts/")
        and path.endswith(TYPESCRIPT_SUFFIXES)
        and not path.endswith((".gen.ts", ".d.ts"))
        and not path.startswith("ts/wasm/")
    )


def _extract_python(source: str, path: str) -> list[Symbol]:
    collector = _SymbolCollector(source, path)
    collector.visit(ast.parse(source))
    return list(collector.found_symbols.values())


def _extract_typescript(files: list[tuple[str, str]]) -> list[list[Symbol]]:
    """One Node process for all files, since loading the compiler is the slow part."""
    if not files:
        return []
    listing = subprocess.run(
        ["node", "scripts/list_symbols.mjs"],  # noqa: S607
        cwd=TYPESCRIPT_ROOT,
        input=json.dumps([{"path": path, "source": text} for path, text in files]),
        check=False,
        capture_output=True,
        text=True,
    )
    if listing.returncode != 0:
        message = (
            f"cannot list TypeScript names (run `npm ci` in ts/):\n{listing.stderr}"
        )
        raise RuntimeError(message)
    extracted: list[list[Symbol]] = []
    for (path, source), entry in zip(files, json.loads(listing.stdout), strict=True):
        if "error" in entry:
            message = f"{path}: {entry['error']}"
            raise SyntaxError(message)
        lines = source.splitlines()
        found: dict[tuple[str, str], Symbol] = {}
        for item in entry["symbols"]:
            line = item["line"]
            context = "\n".join(lines[max(line - 2, 0) : line + CONTEXT_LINES_AFTER])
            symbol = Symbol(path=path, context=context, **item)
            found.setdefault((symbol.kind, symbol.qualified_name), symbol)
        extracted.append(list(found.values()))
    return extracted


def extract_all(files: list[tuple[str, str]]) -> list[list[Symbol]]:
    """Symbols of each ``(path, source)`` pair, in order."""
    typescript = iter(
        _extract_typescript([f for f in files if not f[0].endswith(".py")])
    )
    return [
        _extract_python(source, path) if path.endswith(".py") else next(typescript)
        for path, source in files
    ]


def extract_symbols(source: str, path: str) -> list[Symbol]:
    return extract_all([(path, source)])[0]


def find_new_symbols(changes: list[SourceChange]) -> list[Symbol]:
    added_symbols: list[Symbol] = []
    removed_names: Counter[tuple[str, str]] = Counter()
    extracted = iter(
        extract_all(
            [
                (change.path, source)
                for change in changes
                for source in (change.base_source, change.head_source)
            ]
        )
    )
    for _change in changes:
        base_symbols = {(s.kind, s.qualified_name): s for s in next(extracted)}
        head_symbols = {(s.kind, s.qualified_name): s for s in next(extracted)}
        added_symbols += [s for k, s in head_symbols.items() if k not in base_symbols]
        removed_names.update(
            (s.kind, s.name) for k, s in base_symbols.items() if k not in head_symbols
        )
    new_symbols: list[Symbol] = []
    for symbol in added_symbols:
        if removed_names[symbol.kind, symbol.name] > 0:
            # Moved, or its owner was renamed: one removal excuses one addition.
            removed_names[symbol.kind, symbol.name] -= 1
        else:
            new_symbols.append(symbol)
    return new_symbols


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", *arguments],  # noqa: S607
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def read_changes(root: Path, base_ref: str | None = None) -> list[SourceChange]:
    """Staged changes, or those committed since ``base_ref``."""
    compared = ["--cached"] if base_ref is None else [base_ref, "HEAD"]
    old_revision, new_revision = (
        base_ref or "HEAD",
        "" if base_ref is None else "HEAD",
    )
    fields = run_git(root, "diff", *compared, "--name-status", "-M", "-z").split("\0")
    changes: list[SourceChange] = []
    position = 0
    while position < len(fields) - 1:
        status = fields[position][0]
        path_count = 2 if status in {"R", "C"} else 1
        paths = fields[position + 1 : position + 1 + path_count]
        position += 1 + path_count
        old_path, new_path = paths[0], paths[-1]
        if not is_judged_path(new_path):
            continue
        # A copy leaves the original in place, so every symbol in the copy is new.
        has_base = status not in {"A", "C"} and is_judged_path(old_path)
        base_source = (
            run_git(root, "show", f"{old_revision}:{old_path}") if has_base else ""
        )
        head_source = (
            "" if status == "D" else run_git(root, "show", f"{new_revision}:{new_path}")
        )
        changes.append(SourceChange(new_path, base_source, head_source))
    return changes


def read_usages(root: Path, symbol: Symbol) -> list[str]:
    """Other staged lines that use the name, so a grader can see what it holds."""
    pathspecs = ["*.py"] if symbol.path.endswith(".py") else ["ts/*.ts", "ts/*.mjs"]
    search = subprocess.run(  # noqa: S603
        ["git", "grep", "--cached", "-n", "-w", "-F", symbol.name, "--", *pathspecs],  # noqa: S607
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if search.returncode > 1:
        raise RuntimeError(search.stderr)
    usages: list[str] = []
    for match in search.stdout.splitlines():
        path, line, text = match.split(":", 2)
        if (path, int(line)) != (symbol.path, symbol.line):
            usages.append(f"{path}:{line}: {text.strip()}")
    return usages[:MAX_USAGE_LINES]


def main() -> None:
    new_symbols = find_new_symbols(read_changes(Path.cwd()))
    json.dump([asdict(symbol) for symbol in new_symbols], sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
