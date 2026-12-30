# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Answer-key import adapters normalize to local questions/answers lists."""

from __future__ import annotations

import pytest

from src.algorithm.evaluation.answer_key_sources import (
    build_local_evaluation_mapping,
    local_answers_from_omr_response,
)
from src.utils.exceptions import InputConfigurationError


def test_local_answers_from_omr_response_keeps_questions_in_order() -> None:
    questions, answers = local_answers_from_omr_response(
        {"q2": "B", "q1": "A", "roll": "01"},
        ["q1", "q2"],
        empty_value="-",
    )
    assert questions == ["q1", "q2"]
    assert answers == ["A", "B"]


def test_local_answers_from_omr_response_rejects_empty_marked_questions() -> None:
    with pytest.raises(InputConfigurationError, match="empty answers"):
        local_answers_from_omr_response(
            {"q1": "-", "q2": "A"},
            ["q1", "q2"],
            empty_value="-",
        )


def test_local_answers_from_omr_response_infers_non_empty_when_order_omitted() -> None:
    questions, answers = local_answers_from_omr_response(
        {"q2": "B", "q1": "-", "q3": "C"},
        None,
        empty_value="-",
    )
    assert questions == ["q2", "q3"]
    assert answers == ["B", "C"]


def test_evaluation_as_local_is_canonical_source_type() -> None:
    mapping = build_local_evaluation_mapping(
        questions_in_order=["q1", "q2"],
        answers_in_order=["A", "B"],
        marking_schemes={
            "DEFAULT": {"correct": "1", "incorrect": "0", "unmarked": "0"}
        },
    )
    assert mapping["source_type"] == "local"
    assert mapping["options"]["questions_in_order"] == ["q1", "q2"]
    assert mapping["options"]["answers_in_order"] == ["A", "B"]
    assert "csv" not in mapping["options"]
