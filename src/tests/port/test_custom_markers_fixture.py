# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate for best_marker_match: the committed TS fixture holds the Python results on seeded
# patches with an embedded marker. Regenerate with:
# OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_custom_markers_fixture.py

import json
import os
from pathlib import Path

import numpy as np

from src.processors.custom_markers import best_marker_match

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "custom_markers_cases.json"
)


def _case(rng: np.random.Generator, index: int) -> dict:
    marker = rng.integers(0, 256, size=(12 + index % 7, 12 + index % 5), dtype=np.uint8)
    patch = rng.integers(0, 256, size=(44 + index % 9, 50 + index % 11), dtype=np.uint8)
    top = int(rng.integers(0, patch.shape[0] - marker.shape[0]))
    left = int(rng.integers(0, patch.shape[1] - marker.shape[1]))
    if index % 4 != 3:
        patch[top : top + marker.shape[0], left : left + marker.shape[1]] = marker
    low, high, steps = [(85, 115, 5), (80, 120, 9), (50, 150, 4), (95, 105, 3)][
        index % 4
    ]
    match = best_marker_match(patch, marker, low, high, steps)
    return {
        "patch": patch.tolist(),
        "marker": marker.tolist(),
        "rescaleLow": low,
        "rescaleHigh": high,
        "steps": steps,
        "match": None
        if match is None
        else {
            "x": match.x,
            "y": match.y,
            "scale": match.scale,
            "score": match.score,
        },
    }


def _expected() -> list[dict]:
    rng = np.random.default_rng(20261208)
    return [_case(rng, index) for index in range(24)]


def test_fixture_matches_python_best_marker_match() -> None:
    expected = _expected()
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(expected) + "\n", encoding="utf-8")
    actual = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert actual == expected
