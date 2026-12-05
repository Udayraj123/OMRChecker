# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle for the colour conversion in ts/src/utils/colour_bgr.ts (MathUtils.convert_to_bgr).

Every matplotlib named colour, the hex forms the evaluation schema accepts, and invalid inputs are
run through the real conversion. Invalid inputs are recorded as their exception type.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.utils.constants import MATPLOTLIB_COLORS
from src.utils.math import MathUtils

FIXTURE = (
    Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "bgr_colour_cases.json"
)

HEX_CASES = [
    "#abc",
    "#abcd",
    "#aabbcc",
    "#aabbccdd",
    "#000",
    "#fff",
    "#1a2b3c",
    "#1A2B3C",
    "#80808080",
    "#0f8",
]
ERROR_CASES = ["notacolour", "#12"]


def _record(colour: str) -> dict[str, object]:
    try:
        blue, green, red = MathUtils.convert_to_bgr(colour)
    except Exception as error:  # noqa: BLE001
        return {"colour": colour, "error": type(error).__name__}
    return {"colour": colour, "bgr": [blue, green, red]}


def build_cases() -> dict[str, object]:
    names = sorted(MATPLOTLIB_COLORS.keys())
    return {"cases": [_record(colour) for colour in [*names, *HEX_CASES, *ERROR_CASES]]}


def write_fixture() -> Path:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(build_cases(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return FIXTURE
