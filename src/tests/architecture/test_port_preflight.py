# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.tests.architecture.port_preflight import preflight

if TYPE_CHECKING:
    from pathlib import Path


def _project(root: Path, modules: dict[str, str]) -> Path:
    (root / "ts").mkdir(parents=True)
    listed = [{"python": name} for name in modules]
    (root / "ts" / "port_modules.json").write_text(
        json.dumps({"modules": listed}), encoding="utf-8"
    )
    for name, source in modules.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return root


def test_preflight_reports_violations_for_every_listed_module(tmp_path: Path) -> None:
    root = _project(
        tmp_path,
        {
            "src/ok.py": "def f(xs: list[float]) -> list[float]:\n    return xs\n",
            "src/bad.py": "Point = tuple[float, float]\n\ndef f(p: list) -> list:\n    return p\n",
        },
    )
    report = preflight(root)
    assert list(report) == ["src/bad.py"]
    rules = " ".join(report["src/bad.py"])
    assert "[module-type-alias]" in rules
    assert "[bare-container-annotation]" in rules


def test_preflight_reports_a_listed_module_that_is_missing(tmp_path: Path) -> None:
    root = _project(tmp_path, {})
    (root / "ts" / "port_modules.json").write_text(
        json.dumps({"modules": [{"python": "src/gone.py"}]}), encoding="utf-8"
    )
    assert preflight(root) == {
        "src/gone.py": ["module listed in port_modules.json does not exist"]
    }
