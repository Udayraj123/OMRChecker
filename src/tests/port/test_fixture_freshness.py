# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The generated TS fixtures are rebuilt only when their Python inputs change."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.tests.port.regenerate_fixtures import source_fingerprint

if TYPE_CHECKING:
    from pathlib import Path


def _project(root: Path) -> Path:
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (root / "ts" / "fixtures").mkdir(parents=True)
    (root / "ts" / "port_modules.json").write_text("{}", encoding="utf-8")
    (root / "ts" / "fixtures" / "generated.json").write_text("[]", encoding="utf-8")
    (root / "samples" / "3-answer-key").mkdir(parents=True)
    (root / "samples" / "3-answer-key" / "config.json").write_text(
        "{}", encoding="utf-8"
    )
    return root


def test_fingerprint_is_stable_for_unchanged_inputs(tmp_path: Path) -> None:
    root = _project(tmp_path)
    assert source_fingerprint(root) == source_fingerprint(root)


def test_fingerprint_changes_when_a_python_source_changes(tmp_path: Path) -> None:
    root = _project(tmp_path)
    before = source_fingerprint(root)
    (root / "src" / "pkg" / "mod.py").write_text("x = 2\n", encoding="utf-8")
    assert source_fingerprint(root) != before


def test_fingerprint_changes_when_a_sample_input_changes(tmp_path: Path) -> None:
    root = _project(tmp_path)
    before = source_fingerprint(root)
    (root / "samples" / "3-answer-key" / "config.json").write_text(
        '{"a": 1}', encoding="utf-8"
    )
    assert source_fingerprint(root) != before
