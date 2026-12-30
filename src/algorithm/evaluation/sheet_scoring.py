# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Sheet score and explanation for a local answer key: section marks per question, then the sum.

Port scope: no I/O, no logging, no classes. Section 0 is the DEFAULT scheme; section k
(k >= 1) applies to the questions in section_questions[k]. The caller passes questions in
questions_in_order, so the running sum matches production's order.

Each question has its allowed answers (one for a standard answer, several for a multiple-correct
answer) and its weights: empty for standard and multiple-correct answers (section marks apply),
one weight per allowed answer for weighted answers.
"""

from __future__ import annotations

from src.algorithm.evaluation.question_scoring import (
    question_delta,
    question_verdict,
    sheet_total,
    weighted_question_delta,
)
from src.utils.checked_access import contains, require_index
from src.utils.field_string import expand_field_range, split_field_range


def parse_mark(mark: str) -> float:
    """A marking value: a number, or a fraction such as '-2/3' (like parse_float_or_fraction)."""
    slash = mark.find("/")
    if slash < 0:
        return float(mark)
    numerator = float(mark[:slash])
    denominator = float(mark[slash + 1 :])
    return numerator / denominator


def expand_fields(field_strings: list[str]) -> list[str]:
    """Labels for questions_in_order or a section's questions (like parse_fields)."""
    labels: list[str] = []
    for field_string in field_strings:
        parsed = split_field_range(field_string)
        # Literal statuses: module constants are not exported to TypeScript (field_string.py).
        if parsed.status == "malformed":
            malformed_msg = f"Malformed range in fields string: '{field_string}'"
            raise ValueError(malformed_msg)
        if parsed.status == "reversed":
            reversed_msg = f"Invalid range in fields string: '{field_string}'"
            raise ValueError(reversed_msg)
        for label in expand_field_range(parsed):
            if contains(label, labels):
                repeated_msg = f"Field '{label}' is repeated in the fields string"
                raise ValueError(repeated_msg)
            labels.append(label)
    return labels


def section_index_for(question: str, section_questions: list[list[str]]) -> int:
    for index in range(1, len(section_questions)):
        if contains(question, require_index(section_questions, index)):
            return index
    return 0


def resolve_question_delta(
    allowed_answers: list[str],
    weights: list[float],
    marked_answer: str,
    empty_value: str,
    section_marks: list[float],
) -> float:
    """Delta for one question: its weights if it has them, else the section marks [correct, incorrect, unmarked]."""
    if len(weights) == 0:
        return question_delta(
            allowed_answers,
            marked_answer,
            empty_value,
            require_index(section_marks, 0),
            require_index(section_marks, 1),
            require_index(section_marks, 2),
        )
    return weighted_question_delta(
        allowed_answers,
        weights,
        marked_answer,
        empty_value,
        require_index(section_marks, 1),
        require_index(section_marks, 2),
    )


def sheet_score(  # noqa: PLR0913
    questions: list[str],
    answers: list[list[str]],
    weights: list[list[float]],
    marked_answers: list[str],
    empty_value: str,
    section_questions: list[list[str]],
    section_marks: list[list[float]],
) -> float:
    deltas: list[float] = []
    for index in range(len(questions)):
        section = section_index_for(require_index(questions, index), section_questions)
        deltas.append(
            resolve_question_delta(
                require_index(answers, index),
                require_index(weights, index),
                require_index(marked_answers, index),
                empty_value,
                require_index(section_marks, section),
            )
        )
    return sheet_total(deltas)


def verdict_label(verdict: str, delta: float, weights: list[float]) -> str:
    """Schema verdict shown in the explanation (Python: SchemaVerdict.title()); a negative weight is incorrect."""
    if len(weights) > 0 and delta < 0:
        return "Incorrect"
    if verdict == "answer-match":
        return "Correct"
    if verdict == "unmarked":
        return "Unmarked"
    return "Incorrect"


def explanation_verdict(
    allowed_answers: list[str],
    weights: list[float],
    marked_answer: str,
    empty_value: str,
) -> str:
    """Python's verdict text: a multiple-correct or weighted match names the matched answer (answer-match-BC)."""
    verdict = question_verdict(allowed_answers, marked_answer, empty_value)
    if verdict == "answer-match" and (len(allowed_answers) > 1 or len(weights) > 0):
        return f"answer-match-{marked_answer}"
    return verdict


def weighted_answer_cell(allowed_answers: list[str], weights: list[float]) -> str:
    """Python str() of a weighted answer item: a list of [answer, score] pairs."""
    pairs = [
        "["
        + repr(require_index(allowed_answers, index))
        + ", "
        + str(require_index(weights, index))
        + "]"
        for index in range(len(allowed_answers))
    ]
    return "[" + ", ".join(pairs) + "]"


def weighted_marking_cell(
    section_marks: list[float], allowed_answers: list[str], weights: list[float]
) -> str:
    """Python's Marking Scheme cell of a weighted question: its marking values, then its weights."""
    entries = [
        repr("answer-match-" + require_index(allowed_answers, index))
        + ": "
        + str(require_index(weights, index))
        for index in range(len(allowed_answers))
    ]
    base = (
        "'answer-match': "
        + str(require_index(section_marks, 0))
        + ", 'no-answer-match': "
        + str(require_index(section_marks, 1))
        + ", 'unmarked': "
        + str(require_index(section_marks, 2))
    )
    return "Custom Weights: {" + base + ", " + ", ".join(entries) + "}"


def answer_cell(allowed_answers: list[str], weights: list[float]) -> str:
    """Python str() of an answer item: a standard answer as is, several answers as a list repr."""
    if len(weights) > 0:
        return weighted_answer_cell(allowed_answers, weights)
    if len(allowed_answers) == 1:
        return require_index(allowed_answers, 0)
    quoted = [
        repr(require_index(allowed_answers, index))
        for index in range(len(allowed_answers))
    ]
    return "[" + ", ".join(quoted) + "]"


def explanation_header(has_custom_marking: bool) -> list[str]:  # noqa: FBT001
    header = ["Question", "Marked", "Answer(s)", "Verdict", "Delta", "Score"]
    if has_custom_marking:
        header.insert(0, "Marking Scheme")
    return header


def sheet_explanation(  # noqa: PLR0913
    questions: list[str],
    answers: list[list[str]],
    weights: list[list[float]],
    marked_answers: list[str],
    empty_value: str,
    section_questions: list[list[str]],
    section_keys: list[str],
    section_marks: list[list[float]],
    has_custom_marking: bool,  # noqa: FBT001
) -> list[list[str]]:
    """Explanation table for a sheet: header first, then one row per question (Python: ScoringExplanation)."""
    deltas: list[float] = []
    for index in range(len(questions)):
        section = section_index_for(require_index(questions, index), section_questions)
        deltas.append(
            resolve_question_delta(
                require_index(answers, index),
                require_index(weights, index),
                require_index(marked_answers, index),
                empty_value,
                require_index(section_marks, section),
            )
        )
    rows = [explanation_header(has_custom_marking)]
    for index in range(len(questions)):
        row_section = section_index_for(
            require_index(questions, index), section_questions
        )
        allowed = require_index(answers, index)
        question_weights = require_index(weights, index)
        marked_answer = require_index(marked_answers, index)
        verdict = explanation_verdict(
            allowed, question_weights, marked_answer, empty_value
        )
        base = question_verdict(allowed, marked_answer, empty_value)
        row: list[str] = []
        if has_custom_marking:
            row.append(
                require_index(section_keys, row_section)
                if len(question_weights) == 0
                else weighted_marking_cell(
                    require_index(section_marks, row_section),
                    allowed,
                    question_weights,
                )
            )
        row.append(require_index(questions, index))
        row.append(marked_answer)
        row.append(answer_cell(allowed, question_weights))
        row.append(
            f"{verdict_label(base, require_index(deltas, index), question_weights)} ({verdict})"
        )
        row.append(str(round(require_index(deltas, index), 2)))
        row.append(str(round(sheet_total(deltas[: index + 1]), 2)))
        rows.append(row)
    return rows
