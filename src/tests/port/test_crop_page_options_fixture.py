# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate: the committed TS fixture must equal what the Python resolver returns now.
# Regenerate with: OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_crop_page_options_fixture.py

import json
import os
from pathlib import Path

from src.processors.crop_page_options import (
    closes_morph_kernel,
    resolve_crop_page_options,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "crop_page_options_cases.json"
)
INPUTS = [
    {},
    {"morphKernel": [15, 15]},
    {"morphKernel": [1, 1]},
    {"useColoredCanny": True},
    {"shouldFailIfPageNotFound": False},
    {
        "morphKernel": [10, 10],
        "useColoredCanny": False,
        "shouldFailIfPageNotFound": True,
    },
]


def _expected_for(raw: dict) -> dict:
    resolved = resolve_crop_page_options(raw)
    return {
        "morph_kernel": list(resolved.morph_kernel),
        "use_colored_canny": resolved.use_colored_canny,
        "should_fail_if_page_not_found": resolved.should_fail_if_page_not_found,
        "closes_morph_kernel": closes_morph_kernel(resolved.morph_kernel),
    }


def test_committed_fixture_matches_python_resolver() -> None:
    cases = [{"input": raw, "expected": _expected_for(raw)} for raw in INPUTS]
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == cases
