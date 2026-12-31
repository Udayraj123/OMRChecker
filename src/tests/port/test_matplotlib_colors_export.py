# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The matplotlib named-colour list the config schema accepts is exported for the TS port."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils.constants import MATPLOTLIB_COLORS

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORT = (
    REPO_ROOT / "ts" / "src" / "schemas" / "generated" / "matplotlib_named_colors.json"
)


def test_export_matches_python_named_colours() -> None:
    # Single-letter names (b, r, y, ...) are RGB tuples in matplotlib; JSON stores them as lists.
    expected = {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in MATPLOTLIB_COLORS.items()
    }
    assert json.loads(EXPORT.read_text(encoding="utf-8")) == expected


def test_export_contains_the_colours_the_schema_enum_lists() -> None:
    exported = json.loads(EXPORT.read_text(encoding="utf-8"))
    assert {"red", "tomato", "xkcd:pale sky blue"} <= set(exported)
