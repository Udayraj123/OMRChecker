# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-question delta and sheet total for a local answer key (no streaks, no weights).

Port scope: no I/O, no logging, no classes, so python2ts can translate it. Production
AnswerMatcher.get_verdict_marking scores the same way for STANDARD and MULTIPLE_CORRECT
answers; a fixture written from it pins this module to that result.
"""

from __future__ import annotations

from src.utils.checked_access import contains, require_index


def question_verdict(
    allowed_answers: list[str], marked_answer: str, empty_value: str
) -> str:
    # Literal verdict strings: module constants are not exported to TypeScript.
    if marked_answer == empty_value:
        return "unmarked"
    if contains(marked_answer, allowed_answers):
        return "answer-match"
    return "no-answer-match"


def question_delta(  # noqa: PLR0913
    allowed_answers: list[str],
    marked_answer: str,
    empty_value: str,
    correct: float,
    incorrect: float,
    unmarked: float,
) -> float:
    verdict = question_verdict(allowed_answers, marked_answer, empty_value)
    if verdict == "unmarked":
        return unmarked
    if verdict == "answer-match":
        return correct
    return incorrect


def sheet_total(deltas: list[float]) -> float:
    return sum(deltas)


def weighted_question_delta(  # noqa: PLR0913
    allowed_answers: list[str],
    weights: list[float],
    marked_answer: str,
    empty_value: str,
    incorrect: float,
    unmarked: float,
) -> float:
    """Multiple-correct answers with weights: the matched answer's own weight (AnswerMatcher)."""
    if marked_answer == empty_value:
        return unmarked
    for index in range(len(allowed_answers)):
        if require_index(allowed_answers, index) == marked_answer:
            return require_index(weights, index)
    return incorrect
