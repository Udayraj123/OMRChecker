# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.layout.custom_columns import (
    concatenate_custom_columns,
    non_custom_labels,
)


def test_custom_column_joins_its_constituent_bubbles_in_order() -> None:
    raw = {"q1": "A", "q2": "", "q3": "C"}
    columns = concatenate_custom_columns(raw, {"Roll": ["q3", "q1"]}, [])
    assert columns == {"Roll": "CA"}


def test_non_custom_labels_keep_their_own_value_after_custom_columns() -> None:
    raw = {"q1": "A", "q2": "B", "Name": "X"}
    columns = concatenate_custom_columns(raw, {"Roll": ["q1", "q2"]}, ["Name"])
    assert columns == {"Roll": "AB", "Name": "X"}


def test_empty_constituents_give_an_empty_column() -> None:
    columns = concatenate_custom_columns({"q1": ""}, {"Roll": ["q1"]}, [])
    assert columns == {"Roll": ""}


def test_non_custom_labels_exclude_custom_constituents() -> None:
    labels = ["q1", "q2", "Name", "q3"]
    assert non_custom_labels(labels, {"Roll": ["q1", "q2"]}) == ["Name", "q3"]


def test_non_custom_labels_are_all_labels_without_custom_columns() -> None:
    assert non_custom_labels(["q1", "q2"], {}) == ["q1", "q2"]
