# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Signal adapters emit domain attrs only, never presentation or animation keys."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SIGNALS = REPO / "src" / "algorithm" / "template" / "detection" / "signals"

# Presentation vocabulary that belongs to the factory3d front end.
BANNED_ATTR_KEYS = frozenset(
    {
        "pace",
        "dwell",
        "dwell_ms",
        "think",
        "thinking",
        "choreography",
        "gltf",
        "clip",
        "animation",
        "sword",
    }
)

# Domain fields describing bubble ambiguity; the only new keys adapters may add.
CONFUSION_ATTR_ALLOWLIST = frozenset(
    {
        "threshold_clarity",
        "mark_state",
        "fill_grayness",
        "in_confusion_zone",
        "confusion_cutoff",
        "center_x_px",
        "center_y_px",
        "bubble_width_px",
        "bubble_height_px",
        "sheet_dimensions_px",
    }
)


def _string_keys(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys.update(
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            keys.add(node.slice.value)
    return keys


def test_signal_adapters_emit_no_presentation_keys() -> None:
    violations = {
        path.name: sorted(_string_keys(path) & BANNED_ATTR_KEYS)
        for path in sorted(SIGNALS.glob("*.py"))
    }
    offenders = {name: keys for name, keys in violations.items() if keys}
    assert not offenders, f"presentation keys on signal attrs: {offenders}"


def test_confusion_allowlist_is_disjoint_from_banned_keys() -> None:
    assert not CONFUSION_ATTR_ALLOWLIST & BANNED_ATTR_KEYS


def test_confusion_attr_names_are_multi_word() -> None:
    assert all("_" in name for name in CONFUSION_ATTR_ALLOWLIST)
