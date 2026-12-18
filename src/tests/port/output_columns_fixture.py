# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

r"""Oracle results for the output column order; the TS replay reads the written fixture.

The regex sort key from before the port is the oracle only: production no longer uses
it (see src/algorithm/template/layout/output_columns.py).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "output_columns_cases.jsonl"
)
ALPHABET = "q1.2x 3"
RANDOM_CASES = 1500
SEED = 20261206
EXPLICIT_LABELS = [
    "q1",
    "q01",
    "q10",
    "q9",
    "Roll",
    "roll",
    "q",
    "q1x2",
    "12q3",
    "q.1",
    "1",
]
SORT_TYPES = ["ALPHANUMERIC", "ALPHABETICAL", "CUSTOM"]
SORT_ORDERS = ["ASC", "DESC"]


def oracle_key(field_label: str) -> tuple[str, int]:
    """(prefix, number) from the regex the sort used before the port; raises like it did."""
    matches = re.findall(r"([^\d]+)(\d*)", field_label)
    prefix, suffix = matches[0]
    return (prefix, int(suffix) if len(suffix) > 0 else 0)


def oracle_sort(columns: list[str], sort_type: str, sort_order: str) -> list[str]:
    reverse = sort_order == "DESC"
    if sort_type == "ALPHANUMERIC":
        return sorted(columns, key=oracle_key, reverse=reverse)
    return sorted(columns, reverse=reverse)


def oracle_missing(
    output_columns: list[str], custom: list[str], parsed: list[str]
) -> list[str]:
    return sorted(set(output_columns) - set(custom) - set(parsed))


def random_labels() -> list[str]:
    rng = random.Random(SEED)  # noqa: S311 - reproducible test data
    labels = [
        "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 6)))
        for _ in range(RANDOM_CASES)
    ]
    return [label for label in labels if label != ""]


def has_text(field_label: str) -> bool:
    return len(re.findall(r"([^\d]+)(\d*)", field_label)) > 0


def build_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for label in EXPLICIT_LABELS + random_labels():
        if has_text(label):
            prefix, number = oracle_key(label)
            records.append(
                {"op": "split", "input": label, "prefix": prefix, "number": number}
            )
        else:
            records.append({"op": "split", "input": label, "error": True})
    texts = [label for label in EXPLICIT_LABELS + random_labels() if has_text(label)]
    rng = random.Random(SEED + 1)  # noqa: S311 - reproducible test data
    for _ in range(600):
        columns = [rng.choice(texts) for _ in range(rng.randint(0, 8))]
        columns = list(dict.fromkeys(columns))
        for sort_type in SORT_TYPES:
            for sort_order in SORT_ORDERS:
                records.append(  # noqa: PERF401 - test data builder
                    {
                        "op": "sort",
                        "columns": columns,
                        "sort_type": sort_type,
                        "sort_order": sort_order,
                        "result": oracle_sort(columns, sort_type, sort_order),
                    }
                )
        custom = [rng.choice(texts) for _ in range(rng.randint(0, 3))]
        parsed = [rng.choice(texts) for _ in range(rng.randint(0, 5))]
        output = columns + custom
        records.append(
            {
                "op": "missing",
                "output": output,
                "custom": custom,
                "parsed": parsed,
                "result": oracle_missing(output, custom, parsed),
            }
        )
    return records


def write_fixture() -> None:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in build_records()]
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="utf-8")
