# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

from src.tests.architecture.naming_judge import (
    MAX_SUGGESTIONS,
    check_symbols,
    combine_grades,
    compute_score,
    describe_token_usage,
    grader_command,
    passes_rubric,
    read_verdicts,
    record_grades,
    record_override,
    verdict_key,
)
from src.tests.architecture.new_symbols import Symbol

if TYPE_CHECKING:
    from pathlib import Path


def make_symbol(name: str, context: str = "") -> Symbol:
    return Symbol("function", name, name, "module.py", 1, context)


def make_grade(symbol: Symbol, level: int = 2, **overrides: object) -> dict:
    return {
        "key": verdict_key(symbol),
        "meaning": level,
        "distinctness": level,
        "vocabulary": level,
        "shape": level,
        "reason": "clear enough",
        **overrides,
    }


@pytest.mark.parametrize(
    ("levels", "score", "is_passing"),
    [
        ((2, 2, 2, 2), 100, True),
        ((1, 2, 2, 2), 80, True),
        ((1, 1, 1, 1), 50, False),
        ((0, 2, 2, 2), 60, False),
    ],
)
def test_score_is_computed_from_criterion_levels(
    levels: tuple[int, ...], score: int, *, is_passing: bool
) -> None:
    grade = dict(
        zip(("meaning", "distinctness", "vocabulary", "shape"), levels, strict=True)
    )
    assert compute_score(grade) == score
    assert passes_rubric(grade) is is_passing


def test_key_survives_body_edits_and_changes_on_rename() -> None:
    assert verdict_key(make_symbol("load_sheet", "a")) == verdict_key(
        make_symbol("load_sheet", "b")
    )
    assert verdict_key(make_symbol("load_sheet")) != verdict_key(
        make_symbol("read_sheet")
    )


def test_fixed_checks_need_no_verdict() -> None:
    report = check_symbols([make_symbol("cv"), make_symbol("tmp")], verdicts={})
    assert report.pending_symbols == []
    assert [symbol.name for symbol, _ in report.failures] == ["tmp"]


def test_recorded_grades_settle_pending_names(tmp_path: Path) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    good, bad = make_symbol("load_sheet"), make_symbol("do_it")
    assert check_symbols([good, bad], {}).pending_symbols == [good, bad]

    record_grades(
        [make_grade(good), make_grade(bad, 0, suggestions=["load_sheet_image"])],
        [good, bad],
        ledger,
    )
    report = check_symbols([good, bad], read_verdicts(ledger))

    assert report.pending_symbols == []
    assert [symbol.name for symbol, _ in report.failures] == ["do_it"]
    assert "load_sheet_image" in report.failures[0][1]


@pytest.mark.parametrize(
    "overrides",
    [
        {"meaning": 3},
        {"meaning": True},
        {"reason": " "},
        {"meaning": 0},
    ],
)
def test_invalid_grades_are_refused_without_writing(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    symbol = make_symbol("load_sheet")
    with pytest.raises(ValueError, match="grade"):
        record_grades([{**make_grade(symbol), **overrides}], [symbol], ledger)
    assert not ledger.exists()


def test_a_grade_for_a_name_no_longer_pending_is_ignored(tmp_path: Path) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    symbol = make_symbol("load_sheet")
    record_grades([make_grade(symbol, key="not-pending")], [symbol], ledger)
    assert read_verdicts(ledger) == {}


def test_a_name_is_graded_only_once(tmp_path: Path) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    symbol = make_symbol("load_sheet")
    record_grades([make_grade(symbol)], [symbol], ledger)
    record_grades([make_grade(symbol, 0, suggestions=["x_y"])], [symbol], ledger)
    assert read_verdicts(ledger)[verdict_key(symbol)]["score"] == 100


def test_override_with_a_reason_passes_the_name(tmp_path: Path) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    symbol = make_symbol("tmp")
    with pytest.raises(ValueError, match="reason"):
        record_override(symbol, "", ledger)
    record_override(symbol, "name fixed by an external schema", ledger)
    assert check_symbols([symbol], read_verdicts(ledger)).failures == []


def test_several_graders_are_combined_by_their_median() -> None:
    symbol = make_symbol("load_sheet")
    combined = combine_grades(
        [
            [make_grade(symbol, 2, reason="high")],
            [make_grade(symbol, 0, reason="low", suggestions=["load_scan"])],
            [make_grade(symbol, 1, reason="middle", suggestions=["load_page"])],
        ]
    )
    assert combined == [
        make_grade(symbol, 1, reason="middle", suggestions=["load_scan", "load_page"])
    ]


@pytest.mark.parametrize("grader_count", [0, 1, 2, 5])
def test_median_needs_exactly_three_graders(grader_count: int) -> None:
    grades = [make_grade(make_symbol("load_sheet"))]
    with pytest.raises(ValueError, match="3 grade files"):
        combine_grades([grades] * grader_count)


def test_graders_must_cover_the_same_names() -> None:
    first, second = make_symbol("load_sheet"), make_symbol("read_sheet")
    with pytest.raises(ValueError, match="same names"):
        combine_grades([[make_grade(first)], [make_grade(first)], [make_grade(second)]])


def test_failures_list_suggestions_ranked_by_grader_agreement(
    tmp_path: Path,
) -> None:
    symbol = make_symbol("do_it")
    offered = [
        ["load_scan", "load_sheet", "do_it", "tmp", "not valid"],
        ["load_sheet", "load_page", "load_image"],
        ["load_sheet", "read_sheet", "open_sheet", "load_form"],
    ]
    ledger = tmp_path / "verdicts.jsonl"
    graders = [[make_grade(symbol, 0, suggestions=names)] for names in offered]
    record_grades(combine_grades(graders), [symbol], ledger)
    combined = read_verdicts(ledger)[verdict_key(symbol)]
    assert combined["suggestions"][0] == "load_sheet"
    assert len(combined["suggestions"]) == MAX_SUGGESTIONS
    assert not {"do_it", "tmp", "not valid"} & set(combined["suggestions"])


def test_report_shows_every_suggestion(tmp_path: Path) -> None:
    ledger = tmp_path / "verdicts.jsonl"
    symbol = make_symbol("do_it")
    grade = make_grade(symbol, 0, suggestions=["load_sheet", "read_sheet"])
    record_grades([grade], [symbol], ledger)
    [(_, problem)] = check_symbols([symbol], read_verdicts(ledger)).failures
    assert "load_sheet, read_sheet" in problem


def test_grader_command_saves_its_usage_report(tmp_path: Path) -> None:
    command = grader_command(tmp_path / "pending.json", tmp_path / "grade-a.json")
    assert "--output-format json" in command
    assert command.endswith(f"> {tmp_path / 'grade-a.usage.json'}")


def write_usage(grade_file: Path, seconds_after_grades: int) -> None:
    grade_file.write_text("[]", encoding="utf-8")
    usage_file = grade_file.with_suffix(".usage.json")
    model = {
        "inputTokens": 100,
        "cacheCreationInputTokens": 9000,
        "cacheReadInputTokens": 2000,
        "outputTokens": 400,
    }
    report = {"total_cost_usd": 0.05, "modelUsage": {"one": model, "two": model}}
    usage_file.write_text(json.dumps(report), encoding="utf-8")
    graded_at = grade_file.stat().st_mtime
    os.utime(usage_file, (graded_at, graded_at + seconds_after_grades))


def test_token_usage_totals_every_grader(tmp_path: Path) -> None:
    grade_files = [tmp_path / "grade-b.json", tmp_path / "grade-c.json"]
    for grade_file in grade_files:
        write_usage(grade_file, seconds_after_grades=1)
    assert describe_token_usage(grade_files) == (
        "Grader tokens used: 46,000 (input 400, cache write 36,000, "
        "cache read 8,000, output 1,600), $0.10\n"
    )


def test_missing_old_or_broken_usage_reports_are_left_out(tmp_path: Path) -> None:
    missing, old, broken = (tmp_path / f"{name}.json" for name in "abc")
    missing.write_text("[]", encoding="utf-8")
    write_usage(old, seconds_after_grades=-60)
    write_usage(broken, seconds_after_grades=1)
    broken.with_suffix(".usage.json").write_text("not json", encoding="utf-8")
    os.utime(broken, (0, 0))
    assert describe_token_usage([missing, old, broken]) == ""
