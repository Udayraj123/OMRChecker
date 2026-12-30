# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Conventions: SheetResult.to_json is the serialize SSOT; explain data is not Rich-first."""

from __future__ import annotations

import ast
from pathlib import Path


def _module_ast(relative_path: str) -> ast.Module:
    return ast.parse(Path(relative_path).read_text(encoding="utf-8"))


def _function_named(
    tree: ast.Module, name: str
) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        ):
            return node
    msg = f"function {name} not found"
    raise AssertionError(msg)


def test_server_serialize_sheet_result_only_delegates_to_to_json() -> None:
    tree = _module_ast("src/server/app.py")
    function = _function_named(tree, "serialize_sheet_result")
    returns = [
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Return) and node.value is not None
    ]
    assert len(returns) == 1
    value = returns[0]
    assert isinstance(value, ast.Call)
    assert isinstance(value.func, ast.Attribute)
    assert value.func.attr == "to_json"
    assert isinstance(value.func.value, ast.Name)
    assert value.func.value.id == "result"


def test_scoring_explanation_does_not_import_table_to_df() -> None:
    tree = _module_ast("src/algorithm/evaluation/scoring_explanation.py")
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name.split(".")[0])
    assert "table_to_df" not in imported_names


def test_evaluate_concatenated_response_does_not_call_show_explanation() -> None:
    tree = _module_ast("src/algorithm/evaluation/evaluation_meta.py")
    function = _function_named(tree, "evaluate_concatenated_response")
    called = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "show_explanation" not in called


def test_scoring_explanation_exposes_as_rows() -> None:
    tree = _module_ast("src/algorithm/evaluation/scoring_explanation.py")
    class_def = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ScoringExplanation"
    )
    method_names = {
        node.name
        for node in class_def.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "build_rows" in method_names
    assert "export_csv" in method_names
    assert "show_table" in method_names


def test_evaluation_config_exposes_from_mapping() -> None:
    tree = _module_ast("src/algorithm/evaluation/evaluation_config.py")
    class_def = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EvaluationConfig"
    )
    method_names = {
        node.name
        for node in class_def.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "create_from_mapping" in method_names
