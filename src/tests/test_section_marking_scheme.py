# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.algorithm.evaluation.answer_matcher import AnswerMatcher
from src.algorithm.evaluation.section_marking_scheme import SectionMarkingScheme
from src.schemas.constants import MarkingSchemeType


def create_streak_matcher(marking_type: str) -> AnswerMatcher:
    scheme = SectionMarkingScheme(
        "STREAK",
        {
            "marking_type": marking_type,
            "questions": ["q1..4"],
            "marking": {
                "correct": ["1", "2", "3", "4"],
                "incorrect": ["-1", "-2", "-3", "-4"],
                "unmarked": "0",
            },
        },
        "DEFAULT_SET",
        empty_value="",
    )
    return AnswerMatcher("A", scheme)


def score_streak(matcher: AnswerMatcher, marked_answer: str) -> tuple[float, int, int]:
    _verdict, delta, current_streak, updated_streak = matcher.get_verdict_marking(
        marked_answer, allow_streak=True
    )
    return delta, current_streak, updated_streak


def test_verdict_level_streak_tracks_each_verdict_separately() -> None:
    matcher = create_streak_matcher(MarkingSchemeType.VERDICT_LEVEL_STREAK)

    assert score_streak(matcher, "A") == (1, 0, 1)
    assert score_streak(matcher, "A") == (2, 1, 2)
    assert score_streak(matcher, "B") == (-1, 0, 1)
    assert score_streak(matcher, "A") == (1, 0, 1)


def test_section_level_streak_restarts_when_verdict_changes() -> None:
    matcher = create_streak_matcher(MarkingSchemeType.SECTION_LEVEL_STREAK)

    assert score_streak(matcher, "A") == (1, 0, 1)
    assert score_streak(matcher, "A") == (2, 1, 2)
    assert score_streak(matcher, "B") == (-1, 0, 1)
    assert score_streak(matcher, "B") == (-2, 1, 2)
