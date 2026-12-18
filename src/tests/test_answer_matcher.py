# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import pytest

from src.algorithm.evaluation.answer_matcher import AnswerMatcher
from src.algorithm.evaluation.section_marking_scheme import SectionMarkingScheme
from src.schemas.constants import DEFAULT_SECTION_KEY, AnswerType
from src.utils.exceptions import InputConfigurationError

DEFAULT_MARKING = {"correct": "3", "incorrect": "-1", "unmarked": "0"}


def create_matcher(answer_item) -> AnswerMatcher:
    scheme = SectionMarkingScheme(
        DEFAULT_SECTION_KEY, DEFAULT_MARKING, "DEFAULT_SET", empty_value=""
    )
    return AnswerMatcher(answer_item, scheme)


def get_verdict_and_delta(answer_item, marked_answer) -> tuple[str, float]:
    verdict, delta, _current_streak, _updated_streak = create_matcher(
        answer_item
    ).get_verdict_marking(marked_answer)
    return verdict, delta


@pytest.mark.parametrize(
    ("answer_item", "answer_type"),
    [
        ("A", AnswerType.STANDARD),
        ("AB", AnswerType.STANDARD),
        (["A", "B"], AnswerType.MULTIPLE_CORRECT),
        ([["A", 2], ["B", "1/2"]], AnswerType.MULTIPLE_CORRECT_WEIGHTED),
        ([["A", 1]], AnswerType.MULTIPLE_CORRECT_WEIGHTED),
    ],
)
def test_answer_type_follows_answer_shape(answer_item, answer_type) -> None:
    assert create_matcher(answer_item).answer_type == answer_type


@pytest.mark.parametrize("answer_item", ["", ["A"], [["A", 1, 2]], [["A", [1]]]])
def test_unrecognized_answer_is_a_configuration_error(answer_item) -> None:
    with pytest.raises(InputConfigurationError, match="Unable to determine"):
        create_matcher(answer_item)


@pytest.mark.parametrize(
    ("answer_item", "marked_answer", "verdict", "delta"),
    [
        ("A", "A", "answer-match", 3),
        ("A", "B", "no-answer-match", -1),
        ("A", "", "unmarked", 0),
        ("AB", "A", "no-answer-match", -1),
        (["A", "B"], "B", "answer-match-B", 3),
        (["A", "B"], "AB", "no-answer-match", -1),
        ([["A", 2], ["B", "1/2"]], "B", "answer-match-B", 0.5),
        ([["A", 2], ["C", -2]], "C", "answer-match-C", -2),
        ([["A", 2], ["B", 1]], "D", "no-answer-match", -1),
        ([["A", 2], ["B", 1]], "", "unmarked", 0),
    ],
)
def test_verdict_and_delta_per_answer_type(
    answer_item, marked_answer, verdict, delta
) -> None:
    assert get_verdict_and_delta(answer_item, marked_answer) == (verdict, delta)


def test_negative_weight_counts_as_incorrect() -> None:
    assert (
        AnswerMatcher.get_schema_verdict(
            AnswerType.MULTIPLE_CORRECT_WEIGHTED, "answer-match-C", -2
        )
        == "incorrect"
    )
    assert AnswerMatcher.get_schema_verdict(AnswerType.STANDARD, "answer-match") == (
        "correct"
    )
