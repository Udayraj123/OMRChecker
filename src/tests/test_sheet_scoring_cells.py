# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Explanation cells of the answer key: Python str() and repr() of the answer items."""

from src.algorithm.evaluation.sheet_scoring import (
    answer_cell,
    weighted_answer_cell,
    weighted_marking_cell,
)


def test_plain_answer_is_printed_as_is() -> None:
    assert answer_cell(["B's"], []) == "B's"


def test_list_answer_with_a_quote_uses_repr() -> None:
    assert answer_cell(["B's", "C"], []) == "[\"B's\", 'C']"


def test_list_answer_with_a_double_quote_uses_single_quotes() -> None:
    assert answer_cell(['say "hi"', "C"], []) == "['say \"hi\"', 'C']"


def test_weighted_answer_with_a_quote_uses_repr() -> None:
    assert (
        weighted_answer_cell(["B's", "C"], [1.5, 2.0]) == "[[\"B's\", 1.5], ['C', 2.0]]"
    )


def test_weighted_marking_key_uses_repr() -> None:
    cell = weighted_marking_cell([4.0, -1.0, 0.0], ["B's"], [3.0])
    assert cell == (
        "Custom Weights: {'answer-match': 4.0, 'no-answer-match': -1.0, "
        "'unmarked': 0.0, \"answer-match-B's\": 3.0}"
    )
