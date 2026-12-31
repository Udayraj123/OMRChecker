# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Layout and detection classes never hold drawing objects.

Drawing lives in *_drawing modules and wraps the object it draws, e.g.
``FieldBlockDrawing(field_block).draw_field_block(...)`` at the call site.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

CLASS_MODULES = (
    "src/algorithm/template/layout/field/base.py",
    "src/algorithm/template/layout/field/bubble_field.py",
    "src/algorithm/template/layout/field/text_field.py",
    "src/algorithm/template/layout/field_block/base.py",
    "src/algorithm/template/template.py",
    "src/algorithm/template/detection/base/interpretation.py",
    "src/algorithm/template/detection/bubbles_threshold/objects.py",
    "src/algorithm/template/detection/text_field/interpretation.py",
    "src/algorithm/template/detection/ocr/interpretation.py",
    "src/algorithm/template/detection/barcode/interpretation.py",
)
FORBIDDEN_NAMES = frozenset({"drawing", "drawing_class", "get_drawing_instance"})


def drawing_violations(source: str, path: str) -> list[str]:
    tree = ast.parse(source, filename=path)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            found.append(f"{path}:{node.lineno}: attribute '{node.attr}'")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in FORBIDDEN_NAMES:
                found.append(f"{path}:{node.lineno}: method '{node.name}'")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append(f"{path}:{node.lineno}: name '{node.id}'")
        elif isinstance(node, ast.ImportFrom) and "drawing" in (node.module or ""):
            found.append(f"{path}:{node.lineno}: imports drawing module {node.module}")
        elif isinstance(node, ast.Import):
            found.extend(
                f"{path}:{node.lineno}: imports {alias.name}"
                for alias in node.names
                if "drawing" in alias.name
            )
    return found


def test_layout_and_detection_classes_hold_no_drawing() -> None:
    violations: list[str] = []
    for relative in CLASS_MODULES:
        path = REPO_ROOT / relative
        violations.extend(
            drawing_violations(path.read_text(encoding="utf-8"), relative)
        )
    assert violations == [], "drawing leaked into classes:\n" + "\n".join(violations)


def test_checker_flags_each_kind_of_drawing_leak() -> None:
    leaky = """
from src.algorithm.template.layout.field.field_drawing import FieldDrawing

class Field:
    def __init__(self):
        self.drawing = FieldDrawing(self)

    def get_drawing_instance(self):
        return FieldDrawing(self)
"""
    found = drawing_violations(leaky, "fixture.py")
    assert any("imports drawing module" in item for item in found)
    assert any("attribute 'drawing'" in item for item in found)
    assert any("method 'get_drawing_instance'" in item for item in found)
