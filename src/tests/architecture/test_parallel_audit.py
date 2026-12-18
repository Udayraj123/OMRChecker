# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-field compute must stay free of file-level state so fields can run in parallel.

Merges (update_* methods) stay serial and ordered by template position. The audit
covers the compute methods that produce one field's result.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPUTE_METHODS = ("get_field_detection", "get_field_interpretation")
PASS_MODULES = (
    "src/algorithm/template/detection/bubbles_threshold/detection_pass.py",
    "src/algorithm/template/detection/bubbles_threshold/objects.py",
    "src/algorithm/template/detection/text_field/detection_pass.py",
    "src/algorithm/template/detection/text_field/interpretation_pass.py",
    "src/algorithm/template/detection/base/detection_pass.py",
    "src/algorithm/template/detection/base/interpretation_pass.py",
)


def _touches_shared_state(node: ast.AST) -> bool:
    if not isinstance(node, ast.Attribute):
        return False
    if "aggregates" in node.attr:
        return True
    return (
        isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and isinstance(node.ctx, ast.Store)
    )


def _compute_method_violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for method in ast.walk(tree):
        if (
            not isinstance(method, ast.FunctionDef)
            or method.name not in COMPUTE_METHODS
        ):
            continue
        violations.extend(
            f"{path.name}:{inner.lineno} {method.name} touches {inner.attr}"
            for inner in ast.walk(method)
            if isinstance(inner, ast.Attribute) and _touches_shared_state(inner)
        )
    return violations


@pytest.mark.parametrize("module", PASS_MODULES)
def test_compute_methods_do_not_touch_file_level_state(module: str) -> None:
    assert _compute_method_violations(REPO_ROOT / module) == []


def test_audit_detects_shared_write_in_compute_method(tmp_path: Path) -> None:
    fixture = tmp_path / "bad_pass.py"
    fixture.write_text(
        "class P:\n"
        "    def get_field_detection(self, field):\n"
        "        self.file_level_aggregates['count'] = field\n"
        "        return field\n",
        encoding="utf-8",
    )
    assert _compute_method_violations(fixture) != []
