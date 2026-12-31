# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate: the committed TS fixture must equal CPython's statistics.pstdev results.
# Regenerate with: OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_statistics_pstdev_fixture.py

import json
import os
import random
import statistics
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "pstdev_cases.json"


def _build_cases() -> list[list[float]]:
    rng = random.Random(20261206)  # noqa: S311 - reproducible fixture data, not security
    cases: list[list[float]] = [
        [0.5],
        [3.0, 3.0, 3.0],
        [1e-300, 2e-300, 3e-300],
        [1e300, -1e300],
        [0.1, 0.2, 0.3],
        [5e-324, 1.0],
        [-2.5, 7.25, 1e-9],
    ]
    for _ in range(60):
        size = rng.randint(2, 40)
        # Bubble-style means: 0-255 grey levels rounded to two decimals, as the sheet pipeline produces.
        cases.append([round(rng.uniform(0, 255), 2) for _ in range(size)])
    for _ in range(20):
        size = rng.randint(2, 12)
        cases.append([rng.uniform(-1e6, 1e6) for _ in range(size)])
    return cases


def _expected() -> list[dict]:
    return [
        {"values": values, "pstdev": statistics.pstdev(values)}
        for values in _build_cases()
    ]


def test_fixture_matches_cpython_pstdev() -> None:
    expected = _expected()
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(expected, indent=1) + "\n", encoding="utf-8")
    actual = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert actual == expected
