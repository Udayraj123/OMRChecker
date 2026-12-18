# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The flatten targets declared in Python must match the manifest the TypeScript generator reads.

The convention checks read `FLATTEN_CLASSES` from the module itself, so they run without `ts/`.
This test keeps `ts/port_modules.json` (`flatten.classes`) in step with that declaration.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "ts" / "port_modules.json"


def declared_flatten_classes(path: Path) -> list[str] | None:
    """The names listed in the module-level `FLATTEN_CLASSES = [...]`, or None if absent."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "FLATTEN_CLASSES" for t in node.targets
        ):
            continue
        assert isinstance(node.value, ast.List)
        return [
            str(element.value)
            for element in node.value.elts
            if isinstance(element, ast.Constant)
        ]
    return None


def test_manifest_flatten_classes_match_the_python_declaration() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    from_manifest = {
        entry["python"]: entry["flatten"]["classes"]
        for entry in manifest["modules"]
        if "flatten" in entry
    }
    from_python = {
        python: declared_flatten_classes(REPO_ROOT / python) for python in from_manifest
    }
    assert from_python == from_manifest
