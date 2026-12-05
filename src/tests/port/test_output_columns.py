# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The pure output column order must agree with the former regex sort (see output_columns_fixture)."""

from __future__ import annotations

import pytest

from src.algorithm.template.layout.output_columns import (
    missing_output_columns,
    sorted_output_columns,
    split_label_key,
)
from src.tests.port.output_columns_fixture import build_records, oracle_key


@pytest.mark.parametrize(
    "field_label", ["q1", "q01", "Roll", "12q3", "q.1", "1", "", "123"]
)
def test_label_key_matches_the_regex(field_label: str) -> None:
    try:
        expected = oracle_key(field_label)
    except IndexError:
        with pytest.raises(ValueError, match="no label text"):
            split_label_key(field_label)
        return
    key = split_label_key(field_label)
    assert (key.prefix, key.number) == expected


def test_every_recorded_case_matches_the_regex_oracle() -> None:
    for record in build_records():
        if record["op"] == "split":
            if record.get("error"):
                with pytest.raises(ValueError, match="no label text"):
                    split_label_key(str(record["input"]))
                continue
            key = split_label_key(str(record["input"]))
            assert (key.prefix, key.number) == (record["prefix"], record["number"])
        elif record["op"] == "sort":
            result = sorted_output_columns(
                list(record["columns"]),  # type: ignore[arg-type]
                str(record["sort_type"]),
                str(record["sort_order"]),
            )
            assert result == record["result"], record
        else:
            result = missing_output_columns(
                list(record["output"]),  # type: ignore[arg-type]
                list(record["custom"]),  # type: ignore[arg-type]
                list(record["parsed"]),  # type: ignore[arg-type]
            )
            assert result == record["result"], record
