# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Production functions take explicit parameters: no `**kwargs`, and `*args` only where it is the API.

Forwarding a `**kwargs` bag hides the signature, so the port cannot read it and the flattener cannot
inline a base that uses it. Callers pass values by name instead (AGENTS.md section 6).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# `*args` is the public contract here: any number of values, one or many images, or labels.
# A `None` function name allowlists every function in that file.
VARIADIC_BY_DESIGN: dict[tuple[str, str | None], str] = {
    ("src/utils/logger.py", None): "logging API takes any number of messages",
    ("src/utils/image.py", "resize_to_shape"): "one image or many",
    ("src/utils/image.py", "resize_to_dimensions"): "one image or many",
    ("src/utils/image.py", "normalize"): "one image or many",
    ("src/utils/debug_images.py", "collect_images"): "collects any number of images",
    ("src/utils/stats.py", "__init__"): "StatsByLabel takes any number of labels",
}


def star_arg_violations(source: str) -> list[tuple[str, str]]:
    """`(name, kind)` for each function declaring `**kwargs` or `*args`."""
    found: list[tuple[str, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if node.args.kwarg is not None:
            found.append((node.name, "**kwargs"))
        if node.args.vararg is not None:
            found.append((node.name, "*args"))
    return found


def is_allowed(rel: str, name: str, kind: str) -> bool:
    if kind == "**kwargs":
        return False
    return (rel, None) in VARIADIC_BY_DESIGN or (rel, name) in VARIADIC_BY_DESIGN


def test_detects_star_args_and_kwargs_in_a_snippet() -> None:
    assert star_arg_violations("def f(a, *args, **kwargs):\n    pass\n") == [
        ("f", "**kwargs"),
        ("f", "*args"),
    ]
    assert star_arg_violations("def f(a, b):\n    pass\n") == []


def test_kwargs_is_never_allowed_and_varargs_only_on_the_allowlist() -> None:
    assert not is_allowed("src/utils/logger.py", "debug", "**kwargs")
    assert is_allowed("src/utils/logger.py", "debug", "*args")
    assert not is_allowed("src/utils/file.py", "load_json", "*args")


def test_production_code_has_no_star_args_outside_the_api_allowlist() -> None:
    violations: dict[str, list[str]] = {}
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        if "tests" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        found = [
            f"{name}:{kind}"
            for name, kind in star_arg_violations(path.read_text(encoding="utf-8"))
            if not is_allowed(rel, name, kind)
        ]
        if found:
            violations[rel] = found
    assert not violations, (
        f"give these functions named parameters instead of **kwargs or *args: {violations}"
    )
