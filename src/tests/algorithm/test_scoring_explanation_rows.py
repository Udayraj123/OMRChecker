# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""ScoringExplanation stores table rows as data; Rich/CSV are adapters."""

from __future__ import annotations

from typing import override

from src.algorithm.evaluation.scoring_explanation import ScoringExplanation


class _FakeMatcher:
    @override
    def __str__(self) -> str:
        return "A"

    def get_section_explanation(self) -> str:
        return "DEFAULT"

    def get_matched_set_name(self) -> str:
        return "DEFAULT"


def test_as_rows_returns_header_then_question_rows() -> None:
    explanation = ScoringExplanation(
        has_custom_marking=False,
        has_conditional_sets=False,
        show_streak=False,
    )
    explanation.append_question_row(
        _FakeMatcher(),
        "q1",
        "A",
        "correct",
        "answer-match",
        1.0,
        0.0,
        0,
        0,
    )
    rows = explanation.build_rows()
    assert rows[0] == ["Question", "Marked", "Answer(s)", "Verdict", "Delta", "Score"]
    assert rows[1][0] == "q1"
    assert rows[1][1] == "A"
    assert rows[1][4] == "1.0"
    assert rows[1][5] == "1.0"


def test_export_csv_writes_from_row_data(tmp_path) -> None:
    explanation = ScoringExplanation(
        has_custom_marking=False,
        has_conditional_sets=False,
        show_streak=False,
    )
    explanation.append_question_row(
        _FakeMatcher(),
        "q1",
        "A",
        "correct",
        "answer-match",
        1.0,
        0.0,
        0,
        0,
    )
    csv_path = tmp_path / "explain.csv"
    explanation.export_csv(csv_path)
    text = csv_path.read_text(encoding="utf-8")
    assert "Question" in text
    assert "q1" in text
