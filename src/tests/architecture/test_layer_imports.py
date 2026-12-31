# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Import direction between layers: leaf packages never reach back into detection."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2]

# package that must stay a leaf -> prefixes it may not import
FORBIDDEN = {
    "core/run_log": ("src.algorithm",),
    "core/metrics": ("src.algorithm",),
    "visualizers": ("src.algorithm",),
}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_leaf_package_does_not_import_detection(package: str) -> None:
    offenders = {
        str(path.relative_to(SRC)): sorted(
            module
            for module in _imported_modules(path)
            if module.startswith(FORBIDDEN[package])
        )
        for path in sorted((SRC / package).rglob("*.py"))
        if "tests" not in path.parts
    }
    assert {name: mods for name, mods in offenders.items() if mods} == {}
