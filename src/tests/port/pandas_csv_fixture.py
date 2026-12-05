# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle for the CSV shim that replaces pandas in the port (ts/src/runtime/pandas_csv_shim.ts).

Each case runs the real Python call site and records its bytes or values:
- the results/manual writers in src/algorithm/template/directory_handler.py (header row and data row),
- table_to_df(...).to_csv in src/utils/parsing.py (the scoring explanation export),
- read_csv_answer_key in src/algorithm/evaluation/answer_key_sources.py.

The TS replay reads the written fixture, so no pandas value is copied by hand.
"""

from __future__ import annotations

import json
import tempfile
from csv import QUOTE_NONNUMERIC
from pathlib import Path

import pandas as pd
from rich.table import Table

from src.algorithm.evaluation.answer_key_sources import read_csv_answer_key
from src.utils.parsing import table_to_df

FIXTURE = (
    Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "pandas_csv_cases.json"
)

HEADER_CASES: list[list[str | None]] = [
    ["Roll", "Q1", "Q2"],
    ["Name", "Comma, here", 'Quote "x"'],
]
ROW_CASES: list[list[str | None]] = [
    ["12", "A", "B", "C"],
    ["", "line1\nline2", " leading", "é unicode"],
    ["x", None, "end"],
    ["1,2", 'say "hi"', "tab\there"],
]
TABLE_CASES: list[tuple[list[str], list[list[str | None]]]] = [
    (["Marking Scheme", "Q1"], [["DEFAULT", "+1"], ["CUSTOM", "-0.5"]]),
    (
        ["Question", "Verdict", "Score"],
        [["q1", "correct", "1.0"], ["q2", "wrong", "0"]],
    ),
]
READ_CASES = [
    "1,A\n2,B\n",
    "4,A B\n",
    "5,\n",
    "1,A,B\n",
    '6,"A,B"\n',
    "2, C \n",
    '3,"[""A"", ""B""]"\n',
    "1,A\n\n2,B\n",
]


def _pandas_rows_text(rows: list[list[str | None]], *, as_header: bool) -> str:
    # Mirrors DirectoryHandler: the header is a one-row frame, a data row is transposed.
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / "out.csv"
        if as_header:
            pd.DataFrame([rows[0]], dtype=str).to_csv(
                target, mode="a", quoting=QUOTE_NONNUMERIC, header=False, index=False
            )
        else:
            for row in rows:
                pd.DataFrame(row, dtype=str).T.to_csv(
                    target,
                    mode="a",
                    quoting=QUOTE_NONNUMERIC,
                    header=False,
                    index=False,
                )
        return target.read_bytes().decode("utf-8")


def _table_text(headers: list[str], rows: list[list[str | None]]) -> str:
    table = Table(title="fixture")
    for header in headers:
        table.add_column(header)
    for row in rows:
        table.add_row(*row)
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / "table.csv"
        table_to_df(table).to_csv(target, quoting=QUOTE_NONNUMERIC, index=False)
        return target.read_bytes().decode("utf-8")


def _read_answer_key(text: str) -> dict[str, object]:
    # A row the Python reader rejects is an oracle result too: the port must reject it.
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / "answers.csv"
        target.write_text(text, encoding="utf-8")
        try:
            questions, answers = read_csv_answer_key(target)
        except Exception as error:  # noqa: BLE001 - the error type is the recorded result
            return {"error": type(error).__name__}
    return {"questions": list(questions), "answers": list(answers)}


def build_cases() -> dict[str, list]:
    writer = [
        {
            "kind": "header",
            "rows": [row],
            "bytes": _pandas_rows_text([row], as_header=True),
        }
        for row in HEADER_CASES
    ]
    writer += [
        {
            "kind": "rows",
            "rows": [row],
            "bytes": _pandas_rows_text([row], as_header=False),
        }
        for row in ROW_CASES
    ]
    table = [
        {
            "kind": "table",
            "headers": headers,
            "rows": rows,
            "bytes": _table_text(headers, rows),
        }
        for headers, rows in TABLE_CASES
    ]
    reader = [
        {"kind": "answer_key", "csv": text, **_read_answer_key(text)}
        for text in READ_CASES
    ]
    return {"writer": writer, "table": table, "reader": reader}


def write_fixture() -> Path:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(build_cases(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return FIXTURE
