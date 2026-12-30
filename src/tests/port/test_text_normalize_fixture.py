# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate for src/algorithm/template/detection/text_normalize.py: the whitespace set equals
# CPython's str.isspace() over every code point, and the normaliser equals the original re-based code.
# Regenerate with: OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_text_normalize_fixture.py

import json
import os
import random
import re
from pathlib import Path

from src.algorithm.template.detection.text_normalize import normalize_text

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "text_normalize_cases.json"
)
MAX_CODE_POINT = 0x110000
EDGE_TEXTS = [
    "",
    "   ",
    "  ab  cd ",
    "a\tb",
    "a\t\tb",
    "\u00a0x\u3000\u3000y\u00a0",
    "M\u00e9-42",
    "\U0001f600 ok",
    "\x1c\x1d a \x1f",
    "a\u2028\u2029b",
]
ALPHABET = [
    "a",
    "B",
    "7",
    " ",
    "\t",
    "\n",
    "\u00a0",
    "\u3000",
    "\u00e9",
    "\u4e2d",
    "\x1c",
    "-",
    "\u2028",
    "\U0001f600",
]


def _original_normalize(
    text: str,
    clear_whitespace: bool,  # noqa: FBT001 - mirrors the original signature
    max_length: int | None,
    charset: str | None,
) -> str:
    """The pre-port normaliser (TextOCR.normalize_text before the shared module)."""
    stripped_text = text.strip()
    cleaned_text = "".join([c for c in stripped_text if ord(c) < 128])
    if clear_whitespace:
        cleaned_text = re.sub("\\s{2,}", " ", cleaned_text)
    if charset is not None:
        cleaned_text = "".join([c for c in cleaned_text if c in charset])
    if max_length is not None and len(cleaned_text) > max_length:
        cleaned_text = cleaned_text[:max_length]
    return cleaned_text


def _space_ranges() -> list[list[int]]:
    ranges: list[list[int]] = []
    start: int | None = None
    for code_point in range(MAX_CODE_POINT):
        is_space = chr(code_point).isspace()
        if is_space and start is None:
            start = code_point
        if not is_space and start is not None:
            ranges.append([start, code_point - 1])
            start = None
    return ranges


def _build_cases() -> list[dict[str, object]]:
    rng = random.Random(20261210)  # noqa: S311 - reproducible fixture data, not security
    option_grid = [
        (False, None, None),
        (True, None, None),
        (True, 3, None),
        (False, 0, None),
        (True, None, "ab7 "),
        (False, 4, "aB\u00e9"),
    ]
    cases: list[dict[str, object]] = []
    for text in EDGE_TEXTS:
        for clear, max_length, charset in option_grid:
            cases.append(
                {
                    "text": text,
                    "clear": clear,
                    "maxLength": max_length,
                    "charset": charset,
                }
            )
    for _ in range(600):
        text = "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 12)))
        clear, max_length, charset = rng.choice(option_grid)
        cases.append(
            {"text": text, "clear": clear, "maxLength": max_length, "charset": charset}
        )
    for case in cases:
        case["expected"] = normalize_text(
            str(case["text"]),
            bool(case["clear"]),
            _as_int(case["maxLength"]),
            _as_str(case["charset"]),
        )
    return cases


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) else None


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def test_normaliser_matches_the_original_implementation() -> None:
    for case in _build_cases():
        expected = _original_normalize(
            str(case["text"]),
            bool(case["clear"]),
            _as_int(case["maxLength"]),
            _as_str(case["charset"]),
        )
        assert case["expected"] == expected, case


def test_committed_fixture_matches_python() -> None:
    document = {"spaceRanges": _space_ranges(), "cases": _build_cases()}
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(
            json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document
