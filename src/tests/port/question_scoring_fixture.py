# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle deltas from production AnswerMatcher; the TS replay reads the written fixture."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.algorithm.evaluation.answer_matcher import AnswerMatcher
from src.algorithm.evaluation.question_scoring import (
    question_delta,
    question_verdict,
    sheet_total,
    weighted_question_delta,
)
from src.algorithm.evaluation.section_marking_scheme import SectionMarkingScheme
from src.schemas.constants import DEFAULT_SECTION_KEY
from src.utils.parsing import parse_float_or_fraction

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "question_scoring_cases.jsonl"
)
SEED = 20261206
RANDOM_CASES = 800
ALPHABET = ["A", "B", "C", "D", "AB", "1", "01", ""]
MARKS = [-2, -1, 0, 0.5, 1, 2, 3, 4]


def production_delta(
    allowed: list[str], marked: str, empty: str, marks: tuple[float, ...]
) -> tuple[str, float]:
    correct, incorrect, unmarked = marks
    answer_item: str | list[str] = allowed[0] if len(allowed) == 1 else allowed
    scheme = SectionMarkingScheme(
        DEFAULT_SECTION_KEY,
        {"correct": correct, "incorrect": incorrect, "unmarked": unmarked},
        "set",
        empty,
    )
    matcher = AnswerMatcher(answer_item, scheme)
    verdict, delta, _current, _updated = matcher.get_verdict_marking(marked)
    # Multi-correct verdicts carry the matched answer ("answer-match-A"); the port keeps the base.
    base = "answer-match" if str(verdict).startswith("answer-match") else str(verdict)
    return base, float(delta)


def random_case(rng: random.Random) -> tuple[list[str], str, str, tuple[float, ...]]:
    """Returns (allowed answers, marked, empty value, (correct, incorrect, unmarked))."""
    if rng.random() < 0.5:
        allowed = rng.sample(ALPHABET[:6], rng.randint(2, 4))
    else:
        allowed = [rng.choice(ALPHABET[:6])]
    marks = (rng.choice(MARKS), rng.choice(MARKS), rng.choice(MARKS))
    empty = rng.choice(["", "X"])
    marked = rng.choice([*ALPHABET, empty])
    return allowed, marked, empty, marks


WEIGHT_TEXTS = ["2", "-2/3", "0", "3/2", "-1", "4", "1/2"]
WEIGHTED_CASES = 400


def random_weighted_case(
    rng: random.Random,
) -> tuple[list[str], list[str], str, str, tuple[float, ...]]:
    """Returns (allowed answers, weight texts, marked, empty value, (correct, incorrect, unmarked))."""
    allowed = rng.sample(ALPHABET[:6], rng.randint(1, 4))
    weights = [rng.choice(WEIGHT_TEXTS) for _ in allowed]
    marks = (rng.choice(MARKS), rng.choice(MARKS), rng.choice(MARKS))
    empty = rng.choice(["", "X"])
    marked = rng.choice([*ALPHABET, empty])
    return allowed, weights, marked, empty, marks


def production_weighted_delta(
    allowed: list[str],
    weights: list[str],
    marked: str,
    empty: str,
    marks: tuple[float, ...],
) -> float:
    correct, incorrect, unmarked = marks
    answer_item = [
        [answer, weight] for answer, weight in zip(allowed, weights, strict=True)
    ]
    scheme = SectionMarkingScheme(
        DEFAULT_SECTION_KEY,
        {"correct": correct, "incorrect": incorrect, "unmarked": unmarked},
        "set",
        empty,
    )
    matcher = AnswerMatcher(answer_item, scheme)
    _verdict, delta, _current, _updated = matcher.get_verdict_marking(marked)
    return float(delta)


def write_fixture() -> None:
    rng = random.Random(SEED)  # noqa: S311 - reproducible fixture, not security
    lines = []
    for _ in range(RANDOM_CASES):
        allowed, marked, empty, marks = random_case(rng)
        verdict, expected = production_delta(allowed, marked, empty, marks)
        check = question_delta(allowed, marked, empty, *marks)
        if check != expected:
            msg = f"kernel disagrees with production for {allowed!r}, {marked!r}: {check} != {expected}"
            raise AssertionError(msg)
        if question_verdict(allowed, marked, empty) != verdict:
            msg = f"verdict disagrees with production for {allowed!r}, {marked!r}: {verdict}"
            raise AssertionError(msg)
        lines.append(
            json.dumps(
                {
                    "op": "delta",
                    "allowed": allowed,
                    "marked": marked,
                    "empty": empty,
                    "correct": marks[0],
                    "incorrect": marks[1],
                    "unmarked": marks[2],
                    "verdict": verdict,
                    "result": expected,
                }
            )
        )
    for _ in range(WEIGHTED_CASES):
        allowed, weights, marked, empty, marks = random_weighted_case(rng)
        expected = production_weighted_delta(allowed, weights, marked, empty, marks)
        check = weighted_question_delta(
            allowed,
            [parse_float_or_fraction(text) for text in weights],
            marked,
            empty,
            *marks[1:],
        )
        if check != expected:
            msg = f"weighted kernel disagrees with production for {allowed!r}, {marked!r}: {check} != {expected}"
            raise AssertionError(msg)
        lines.append(
            json.dumps(
                {
                    "op": "weighted",
                    "allowed": allowed,
                    "weights": [parse_float_or_fraction(text) for text in weights],
                    "marked": marked,
                    "empty": empty,
                    "incorrect": marks[1],
                    "unmarked": marks[2],
                    "result": expected,
                }
            )
        )
    for size in (0, 1, 5, 22):
        deltas = [rng.choice(MARKS) for _ in range(size)]
        lines.append(
            json.dumps({"op": "total", "deltas": deltas, "result": sheet_total(deltas)})
        )
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="utf-8")
