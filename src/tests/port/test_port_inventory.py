# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Tracks which Python modules the TypeScript port covers (ts/port_inventory.json).

Open modules (partial, todo, blocked) are strict xfails: each one fails today and is reported
as xfailed. When a module is ported, it must be added to ts/port_modules.json and its inventory
status set to ported; until then the strict xfail turns into a failure and asks for that update.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
INVENTORY_PATH = REPO_ROOT / "ts" / "port_inventory.json"
MANIFEST_PATH = REPO_ROOT / "ts" / "port_modules.json"
KNOWN_STATUSES = frozenset(
    {"ported", "exported", "partial", "todo", "blocked", "out_of_scope"}
)
OPEN_STATUSES = frozenset({"partial", "todo", "blocked"})


def _inventory() -> list[dict[str, str]]:
    document = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    return document["modules"]


def _manifest_python_paths() -> set[str]:
    document = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {module["python"] for module in document["modules"]}


def _python_modules_on_disk() -> set[str]:
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "src").rglob("*.py")
        if "tests" not in path.parts
        and "frontend" not in path.parts
        and path.name != "__init__.py"
    }


def test_inventory_lists_every_python_module_and_nothing_else() -> None:
    listed = {entry["python"] for entry in _inventory()}
    assert listed == _python_modules_on_disk(), (
        "add the new module to ts/port_inventory.json (or remove the stale entry)"
    )


def test_inventory_statuses_are_known_and_explained() -> None:
    for entry in _inventory():
        assert entry["status"] in KNOWN_STATUSES, entry
        if entry["status"] in {"out_of_scope", "blocked", "partial"}:
            assert entry.get("reason"), f"{entry['python']} needs a reason"


def test_ported_modules_are_in_the_manifest() -> None:
    manifest = _manifest_python_paths()
    for entry in _inventory():
        if entry["status"] == "ported":
            assert entry["python"] in manifest, entry["python"]


def test_manifest_modules_are_marked_ported() -> None:
    statuses = {entry["python"]: entry["status"] for entry in _inventory()}
    for python_path in _manifest_python_paths():
        assert statuses.get(python_path) == "ported", python_path


_OPEN_CASES = [
    pytest.param(
        entry["python"],
        id=entry["python"].removeprefix("src/"),
        marks=pytest.mark.xfail(
            strict=True,
            reason=f"{entry['status']}: {entry.get('reason', 'not ported yet')}",
        ),
    )
    for entry in _inventory()
    if entry["status"] in OPEN_STATUSES
]


@pytest.mark.parametrize("python_path", _OPEN_CASES)
def test_open_module_is_ported_to_typescript(python_path: str) -> None:
    assert python_path in _manifest_python_paths()
