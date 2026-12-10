# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Registered third-party calls must name a TS runtime helper that exists."""

from __future__ import annotations

import re
from pathlib import Path

from src.tests.architecture.port_conventions import REGISTERED_CALLS

RUNTIME_FILE = (
    Path(__file__).resolve().parents[3] / "ts" / "src" / "runtime" / "py_runtime.ts"
)
RUNTIME_REFERENCE = re.compile(r"^py_runtime\.(\w+)(?:\.(\w+))?")


def _runtime_exports(source: str) -> set[str]:
    names = set(re.findall(r"export (?:function|class|type|const) (\w+)", source))
    names.update(re.findall(r"^\s*(\w+)\(", source, flags=re.MULTILINE))
    return names


def test_registered_runtime_counterparts_exist_in_py_runtime() -> None:
    source = RUNTIME_FILE.read_text(encoding="utf-8")
    exports = _runtime_exports(source)
    missing: list[str] = []
    for call, counterpart in REGISTERED_CALLS.items():
        reference = RUNTIME_REFERENCE.match(counterpart)
        if reference is None:
            continue
        head, member = reference.group(1), reference.group(2)
        head_missing = head not in exports and not re.search(
            rf"export const {head}\b", source
        )
        member_missing = bool(member) and not re.search(rf"\b{member}\s*\(", source)
        if head_missing or member_missing:
            missing.append(f"{call} -> {counterpart}")
    assert not missing, "registered calls without a TS runtime helper:\n" + "\n".join(
        missing
    )
