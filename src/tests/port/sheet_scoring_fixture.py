# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle sheet scores from production scoring; the TS replay reads the written fixture.

Expected scores come from production SectionMarkingScheme and AnswerMatcher, summed in the
order production uses. The real Python Results row is included when it exists.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from src.algorithm.evaluation.answer_matcher import AnswerMatcher
from src.algorithm.evaluation.section_marking_scheme import SectionMarkingScheme
from src.schemas.constants import DEFAULT_SECTION_KEY, Verdict
from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import parse_fields, parse_float_or_fraction

REPO = Path(__file__).resolve().parents[3]
FIXTURE = REPO / "ts" / "fixtures" / "sheet_scoring_cases.jsonl"
SAMPLE = REPO / "samples" / "3-answer-key" / "using-image-grouping"
SEED = 20261206
RANDOM_SHEETS = 200
SYMBOLS = ["A", "B", "C", "D", ""]
FIELD_CASES = [
    ["q1..5"],
    ["q1..3", "q7"],
    ["q1..22"],
    ["Roll"],
    ["q1..3", "q2"],
    ["q5..2"],
    ["q1.2"],
]
MARK_TEXTS = ["2", "-2/3", "0", "1/3", "-1", "4", "0.5", "-2/7", "10/4"]
# Python Results score for this sheet (main.py run on samples/3-answer-key/using-image-grouping).
REAL_SHEET_SCORE = 0.6666666666666685
REAL_SHEET_ID = "angle-1.jpg"


def load_scheme_config() -> tuple[list[str], list[str], list[list[str]], list[str]]:
    """Returns (questions, answers, section question lists, section keys) from evaluation.json."""
    evaluation = json.loads((SAMPLE / "evaluation.json").read_text(encoding="utf-8"))
    options = evaluation["options"]
    questions = parse_fields("questions_in_order", options["questions_in_order"])
    answers = [str(answer) for answer in options["answers_in_order"]]
    schemes = evaluation["marking_schemes"]
    keys = [
        DEFAULT_SECTION_KEY,
        *[key for key in schemes if key != DEFAULT_SECTION_KEY],
    ]
    section_questions: list[list[str]] = [[]]
    section_questions.extend(
        parse_fields(key, schemes[key]["questions"]) for key in keys[1:]
    )
    return questions, answers, section_questions, keys


def production_sheet_score(
    questions: list[str],
    answers: list[str],
    marked: list[str],
    empty: str,
    keys: list[str],
    section_questions: list[list[str]],
    schemes: dict[str, dict],
) -> float:
    """sheet_score (sum of the per-question deltas, as sheet_total)."""
    return sum(
        production_deltas(
            questions, answers, marked, empty, keys, section_questions, schemes
        )
    )


def csv_running_score(deltas: list[float]) -> float:
    """The Results CSV score: evaluation_meta adds each delta to a running score."""
    score = 0.0
    for delta in deltas:
        score += delta
    return score


def production_deltas(
    questions: list[str],
    answers: list[str],
    marked: list[str],
    empty: str,
    keys: list[str],
    section_questions: list[list[str]],
    schemes: dict[str, dict],
) -> list[float]:
    built = []
    for key in keys:
        section_scheme = schemes[key]
        built.append(SectionMarkingScheme(key, section_scheme, "set", empty))
    deltas: list[float] = []
    for index, question in enumerate(questions):
        section = 0
        for candidate in range(1, len(section_questions)):
            if question in section_questions[candidate]:
                section = candidate
                break
        matcher = AnswerMatcher(answers[index], built[section])
        _verdict, delta, _current, _updated = matcher.get_verdict_marking(marked[index])
        deltas.append(delta)
    return deltas


def write_fixture() -> None:
    evaluation = json.loads((SAMPLE / "evaluation.json").read_text(encoding="utf-8"))
    schemes = evaluation["marking_schemes"]
    questions, answers, section_questions, keys = load_scheme_config()
    rng = random.Random(SEED)  # noqa: S311 - reproducible fixture, not security
    lines = []
    for _ in range(RANDOM_SHEETS):
        marked = [rng.choice(SYMBOLS) for _ in questions]
        expected = production_sheet_score(
            questions, answers, marked, "", keys, section_questions, schemes
        )
        lines.append(
            json.dumps(
                {
                    "op": "sheet",
                    "questions": questions,
                    "answers": [[answer] for answer in answers],
                    "weights": [[] for _ in questions],
                    "marked": marked,
                    "empty": "",
                    "section_questions": section_questions,
                    "section_marks": [marks_of(schemes[key]) for key in keys],
                    "result": expected,
                }
            )
        )
    results = REPO / "ts" / "fixtures" / "oracle" / "using-image-grouping.csv"
    with results.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            marked = [row[question] for question in questions]
            expected = production_sheet_score(
                questions, answers, marked, "", keys, section_questions, schemes
            )
            deltas = production_deltas(
                questions, answers, marked, "", keys, section_questions, schemes
            )
            csv_score = csv_running_score(deltas)
            if row["file_id"] == REAL_SHEET_ID and csv_score != REAL_SHEET_SCORE:
                msg = f"production composition {csv_score!r} != Python Results {REAL_SHEET_SCORE!r}"
                raise AssertionError(msg)
            lines.append(
                json.dumps(
                    {
                        "op": "sheet",
                        "questions": questions,
                        "answers": [[answer] for answer in answers],
                        "weights": [[] for _ in questions],
                        "marked": marked,
                        "empty": "",
                        "section_questions": section_questions,
                        "section_marks": [marks_of(schemes[key]) for key in keys],
                        "result": expected,
                    }
                )
            )
    lines.extend(mixed_sheet_records())
    lines.extend(
        json.dumps(field_record(field_strings)) for field_strings in FIELD_CASES
    )
    lines.extend(
        json.dumps(
            {"op": "mark", "text": text, "result": parse_float_or_fraction(text)}
        )
        for text in MARK_TEXTS
    )
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Mixed sheets: standard, multiple-correct and weighted answers in one sheet, scored by production.
MIXED_QUESTIONS = ["q1", "q2", "q3", "q4", "q5", "q6"]
MIXED_SECTIONS: list[list[str]] = [[], ["q5", "q6"]]
MIXED_KEYS = ["DEFAULT", "CUSTOM"]
MIXED_SCHEMES = {
    "DEFAULT": {"correct": "3", "incorrect": "-1", "unmarked": "0"},
    "CUSTOM": {
        "questions": ["q5", "q6"],
        "marking": {"correct": "3", "incorrect": "-2", "unmarked": "1/2"},
    },
}
LETTERS = ["A", "B", "C", "D"]
MULTI_CHOICES = [*LETTERS, "AB"]
WEIGHT_TEXTS = ["2", "-2/3", "0", "3/2", "-1", "4"]
MIXED_SHEETS = 300


def random_answer_item(rng: random.Random) -> tuple[list[str], list[float], object]:
    """Returns (allowed answers, weights or [], production answer item) for one question."""
    kind = rng.randrange(3)
    if kind == 0:
        letter = rng.choice(LETTERS)
        return [letter], [], letter
    if kind == 1:
        allowed = rng.sample(MULTI_CHOICES, rng.randint(2, 3))
        return allowed, [], allowed
    allowed = rng.sample(MULTI_CHOICES, rng.randint(1, 3))
    texts = [rng.choice(WEIGHT_TEXTS) for _ in allowed]
    item = [[letter, text] for letter, text in zip(allowed, texts, strict=True)]
    weights = [parse_float_or_fraction(text) for text in texts]
    return allowed, weights, item


def production_mixed_score(items: list[object], marked: list[str]) -> float:
    built = [
        SectionMarkingScheme(key, MIXED_SCHEMES[key], "set", "") for key in MIXED_KEYS
    ]
    deltas: list[float] = []
    for index, question in enumerate(MIXED_QUESTIONS):
        section = 0
        for candidate in range(1, len(MIXED_SECTIONS)):
            if question in MIXED_SECTIONS[candidate]:
                section = candidate
                break
        matcher = AnswerMatcher(items[index], built[section])
        _verdict, delta, _current, _updated = matcher.get_verdict_marking(marked[index])
        deltas.append(delta)
    return sum(deltas)


def mixed_sheet_records() -> list[str]:
    rng = random.Random(SEED + 1)  # noqa: S311 - reproducible fixture, not security
    section_marks = [marks_of(MIXED_SCHEMES[key]) for key in MIXED_KEYS]
    records = []
    for _ in range(MIXED_SHEETS):
        drawn = [random_answer_item(rng) for _ in MIXED_QUESTIONS]
        items = [item for _, _, item in drawn]
        marked = [rng.choice([*MULTI_CHOICES, ""]) for _ in MIXED_QUESTIONS]
        expected = production_mixed_score(items, marked)
        records.append(
            json.dumps(
                {
                    "op": "sheet",
                    "questions": MIXED_QUESTIONS,
                    "answers": [allowed for allowed, _, _ in drawn],
                    "weights": [weights for _, weights, _ in drawn],
                    "marked": marked,
                    "empty": "",
                    "section_questions": MIXED_SECTIONS,
                    "section_marks": section_marks,
                    "result": expected,
                }
            )
        )
    return records


def field_record(field_strings: list[str]) -> dict[str, object]:
    try:
        labels: list[str] | None = parse_fields("questions_in_order", field_strings)
    except InputConfigurationError:
        labels = None
    return {
        "op": "fields",
        "input": field_strings,
        "error": labels is None,
        "result": labels if labels is not None else [],
    }


def marks_of(section_scheme: dict) -> list[float]:
    """Production's parsed (correct, incorrect, unmarked) for one scheme."""
    marking = section_scheme.get("marking", section_scheme)
    scheme = SectionMarkingScheme(DEFAULT_SECTION_KEY, marking, "set", "")
    return [
        float(scheme.marking[Verdict.ANSWER_MATCH]),
        float(scheme.marking[Verdict.NO_ANSWER_MATCH]),
        float(scheme.marking[Verdict.UNMARKED]),
    ]
