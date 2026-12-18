# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

r"""Oracle results for the field range parser; the TS replay reads the written fixture.

The regex from src/schemas/constants.py is the oracle only: production no longer uses it,
because `re` and Unicode `\\d` cannot be ported (see the heading **Port decisions log (2026-12-03)** in `ts/PORTING-DECISIONS.md`).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from src.schemas.constants import FIELD_STRING_REGEX_GROUPS

FIXTURE = (
    Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "field_string_cases.jsonl"
)
ALPHABET = "q1.2x 3"
RANDOM_CASES = 3000
SEED = 20261204
EXPLICIT = [
    "q1..3",
    "q1...3",
    "q01..03",
    "q1....5",
    "q1..",
    "q.3",
    "x1.2",
    "q1.x",
    "q12.3",
    "q1...",
    "a.b1..3",
    "1q2..3",
    "q1..3..4",
    "q3..3",
    "q4..3",
    "plain",
    "",
]


def oracle(field_string: str) -> tuple[str, str, int, int]:
    """(status, prefix, start, end) from the regex the parser used before the port."""
    if "." not in field_string:
        return ("plain", field_string, 0, 0)
    matches = re.findall(FIELD_STRING_REGEX_GROUPS, field_string)
    if not matches:
        return ("malformed", "", 0, 0)
    prefix, start, end = matches[0]
    status = "reversed" if int(start) >= int(end) else "range"
    return (status, prefix, int(start), int(end))


def expected_labels(status: str, prefix: str, start: int, end: int) -> list[str] | None:
    """Labels the parser must expand to; None when the input is an error."""
    if status == "plain":
        return [prefix]
    if status == "range":
        return [f"{prefix}{number}" for number in range(start, end + 1)]
    return None


def random_inputs() -> list[str]:
    rng = random.Random(SEED)  # noqa: S311 - reproducible test data
    return [
        "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 9)))
        for _ in range(RANDOM_CASES)
    ]


def write_fixture() -> None:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for field_string in EXPLICIT + random_inputs():
        status, prefix, start, end = oracle(field_string)
        record = {
            "input": field_string,
            "status": status,
            "prefix": prefix,
            "start": start,
            "end": end,
            "labels": expected_labels(status, prefix, start, end),
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="utf-8")
