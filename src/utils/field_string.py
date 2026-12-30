# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field range strings such as q1..20, parsed without regular expressions.

Port scope: plain string comparisons, slices, runs and dataclasses only, so the TS port
can transpile it. Digits are ASCII only, a deliberate change from the former regex's
Unicode digit class. src/tests/port/test_field_string.py checks the results against it.
"""

from __future__ import annotations

from dataclasses import dataclass

KIND_DIGIT = "digit"
KIND_DOT = "dot"
KIND_OTHER = "other"
KIND_END = "end"
STATUS_PLAIN = "plain"
STATUS_RANGE = "range"
STATUS_REVERSED = "reversed"
STATUS_MALFORMED = "malformed"


@dataclass(frozen=True)
class CharRun:
    kind: str
    text: str


@dataclass(frozen=True)
class FieldRange:
    status: str
    prefix: str
    start: int
    end: int


def classify_char(char: str) -> str:
    if char == "":
        return KIND_END
    if char == ".":
        return KIND_DOT
    if "0" <= char <= "9":
        return KIND_DIGIT
    return KIND_OTHER


def is_digit_char(char: str) -> bool:
    return classify_char(char) == KIND_DIGIT


def split_char_runs(text: str) -> list[CharRun]:
    # One step past the end classifies as KIND_END, which closes the last run in the loop.
    runs: list[CharRun] = []
    run_kind = ""
    run_text = ""
    for index in range(len(text) + 1):
        char = text[index : index + 1]
        char_kind = classify_char(char)
        if char_kind == run_kind:
            run_text = run_text + char
        else:
            if run_kind != "":
                runs.append(CharRun(run_kind, run_text))
            run_kind = char_kind
            run_text = char
    return runs


def contains_dot_run(runs: list[CharRun]) -> bool:
    for run in runs:  # noqa: SIM110 - port scope: generator expressions are not transpiled
        if run.kind == KIND_DOT:
            return True
    return False


def split_field_range(field_string: str) -> FieldRange:
    r"""Same result as the former regex `([^\.\d]+)(\d+)\.{2,3}(\d+)`, first match only."""
    runs = split_char_runs(field_string)
    if not contains_dot_run(runs):
        return FieldRange(STATUS_PLAIN, field_string, 0, 0)

    # Stages: 0 wants a label run, 1 its digits, 2 two or three dots, 3 the end digits.
    stage = 0
    prefix = ""
    start_digits = ""
    for run in runs:
        if stage == 1 and run.kind == KIND_DIGIT:
            start_digits = run.text
            stage = 2
        elif stage == 2 and run.kind == KIND_DOT and 2 <= len(run.text) <= 3:
            stage = 3
        elif stage == 3 and run.kind == KIND_DIGIT:
            return make_field_range(prefix, start_digits, run.text)
        else:
            stage = 0
            if run.kind == KIND_OTHER:
                prefix = run.text
                stage = 1
    return FieldRange(STATUS_MALFORMED, "", 0, 0)


def make_field_range(prefix: str, start_digits: str, end_digits: str) -> FieldRange:
    start = int(start_digits)
    end = int(end_digits)
    status = STATUS_REVERSED if start >= end else STATUS_RANGE
    return FieldRange(status, prefix, start, end)


def expand_field_range(parsed: FieldRange) -> list[str]:
    """Labels for a parsed field string; the caller has already rejected malformed input."""
    if parsed.status == STATUS_PLAIN:
        return [parsed.prefix]
    labels: list[str] = []
    for number in range(parsed.start, parsed.end + 1):
        labels.append(f"{parsed.prefix}{number}")  # noqa: PERF401 - port scope: no comprehensions
    return labels
