# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# TODO: create class for this to manage evaluation_meta for the directory? (Similar to TemplateFileRunner?)

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from src.core.run_log.kinds import KIND_FILE_EVALUATION_QUESTION_SCORED
from src.schemas.constants import DEFAULT_SECTION_KEY

if TYPE_CHECKING:
    from src.core.run_log.trace import EventTrace


def format_signed_delta(delta: float) -> str:
    """Compact signed delta for smoke labels (``+2``, ``-0.67``, ``0``)."""
    if float(delta).is_integer():
        compact_delta: float | int = int(delta)
    else:
        compact_delta = round(float(delta), 4)
    if compact_delta > 0:
        return f"+{compact_delta}"
    return str(compact_delta)


def format_delta_label(
    *,
    question: str,
    marked_answer: str,
    correct_answer: str,
    delta: float,
) -> str:
    """Simple factory smoke string: ``q1: A == A | +2``."""
    marked_text = marked_answer or "∅"
    answer_text = correct_answer or "∅"
    return f"{question}: {marked_text} == {answer_text} | {format_signed_delta(delta)}"


class QuestionMeta:
    def __init__(  # noqa: PLR0913
        self,
        question,
        question_verdict,
        marked_answer,
        delta,
        current_score,
        answer_matcher,
        bonus_type,
        question_schema_verdict,
        *,
        section: str | None = None,
        index: int = 0,
    ) -> None:
        self.question = question
        self.question_verdict = question_verdict
        self.marked_answer = marked_answer
        self.delta = delta
        self.current_score = current_score
        self.answer_item = answer_matcher.answer_item
        self.answer_type = answer_matcher.answer_type
        self.bonus_type = bonus_type
        self.question_schema_verdict = question_schema_verdict
        self.section = section or DEFAULT_SECTION_KEY
        self.index = index

    def to_dict(self):
        return {
            "question": self.question,
            "question_verdict": self.question_verdict,
            "marked_answer": self.marked_answer,
            "delta": self.delta,
            "current_score": self.current_score,
            "answer_item": self.answer_item,
            "answer_type": self.answer_type,
            "bonus_type": self.bonus_type,
            "question_schema_verdict": self.question_schema_verdict,
            "section": self.section,
            "index": self.index,
        }

    def get_event_attrs(self) -> dict[str, object]:
        """Compact attrs for ``omr.file.evaluation.question_scored`` factory events."""
        answer_text = self.answer_item
        if isinstance(answer_text, (list, tuple)):
            answer_text = ",".join(str(part) for part in answer_text)
        marked = "" if self.marked_answer is None else str(self.marked_answer)
        answer = "" if answer_text is None else str(answer_text)
        delta = round(float(self.delta), 4)
        return {
            "question": str(self.question),
            "index": int(self.index),
            "marked": marked,
            "answer": answer,
            "verdict": str(self.question_schema_verdict),
            "question_verdict": str(self.question_verdict),
            "delta": delta,
            "score": round(float(self.current_score), 4),
            "section": str(self.section),
            "bonus_type": (None if self.bonus_type is None else str(self.bonus_type)),
            # One smoke string for factory3d: "q1: A == A | +2"
            "delta_label": format_delta_label(
                question=str(self.question),
                marked_answer=marked,
                correct_answer=answer,
                delta=delta,
            ),
        }


class EvaluationMeta:
    def __init__(self) -> None:
        self.score = 0.0
        self.questions_meta = {}
        self.explanation_rows = None

    def add_question_meta(self, question, question_meta) -> None:
        self.questions_meta[question] = question_meta.to_dict()

    def to_dict(self, formatted_answers_summary):
        return {
            "score": self.score,
            "questions_meta": self.questions_meta,
            "formatted_answers_summary": formatted_answers_summary,
            "section_scores": section_scores_from_questions(self.questions_meta),
            "explanation_rows": self.explanation_rows,
        }


def section_scores_from_questions(
    questions_meta: dict[str, dict],
) -> list[dict[str, object]]:
    """Aggregate per-section delta totals in first-seen section order."""
    section_totals: dict[str, float] = defaultdict(float)
    section_question_counts: dict[str, int] = defaultdict(int)
    section_order: list[str] = []
    for question_meta in questions_meta.values():
        section = str(question_meta.get("section") or DEFAULT_SECTION_KEY)
        if section not in section_totals:
            section_order.append(section)
        section_totals[section] += float(question_meta.get("delta") or 0)
        section_question_counts[section] += 1
    return [
        {
            "section": section,
            "score": round(section_totals[section], 4),
            "question_count": section_question_counts[section],
        }
        for section in section_order
    ]


def evaluate_concatenated_response(
    concatenated_response,
    evaluation_config_for_response,
    *,
    event_trace: EventTrace | None = None,
    parent_id: str | None = None,
):
    """Score one response. Explanation print/export stay on the config adapters."""
    evaluation_config_for_response.prepare_and_validate_omr_response(
        concatenated_response, allow_streak=True
    )
    evaluation_meta = EvaluationMeta()
    for index, question in enumerate(evaluation_config_for_response.questions_in_order):
        marked_answer = concatenated_response[question]
        (
            delta,
            question_verdict,
            answer_matcher,
            question_schema_verdict,
        ) = evaluation_config_for_response.match_answer_for_question(
            evaluation_meta.score, question, marked_answer
        )
        marking_scheme = evaluation_config_for_response.get_marking_scheme_for_question(
            question
        )
        bonus_type = marking_scheme.get_bonus_type()
        section = (
            answer_matcher.get_section_explanation()
            or getattr(marking_scheme, "section_key", None)
            or DEFAULT_SECTION_KEY
        )
        evaluation_meta.score += delta
        question_meta = QuestionMeta(
            question,
            question_verdict,
            marked_answer,
            delta,
            evaluation_meta.score,
            answer_matcher,
            bonus_type,
            question_schema_verdict,
            section=str(section),
            index=index,
        )
        evaluation_meta.add_question_meta(question, question_meta)
        if event_trace is not None:
            attrs = question_meta.get_event_attrs()
            # Live running counts (Python emit) — factory prefers these over FE tally.
            running_verdict_counts = getattr(
                evaluation_config_for_response, "schema_verdict_counts", None
            )
            if isinstance(running_verdict_counts, dict) and running_verdict_counts:
                attrs["verdict_counts"] = {
                    str(key): int(value)
                    for key, value in running_verdict_counts.items()
                }
            event_trace.add_instant_event(
                KIND_FILE_EVALUATION_QUESTION_SCORED,
                parent_id=parent_id,
                attrs=attrs,
            )

    explanation = evaluation_config_for_response.explanation
    if explanation is not None:
        evaluation_meta.explanation_rows = explanation.build_rows()

    (
        formatted_answers_summary,
        *_,
    ) = evaluation_config_for_response.get_formatted_answers_summary()
    return evaluation_meta.score, evaluation_meta.to_dict(formatted_answers_summary)
