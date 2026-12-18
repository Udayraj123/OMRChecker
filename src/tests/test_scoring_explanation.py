# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.algorithm.evaluation.answer_key_sources import (
    parse_answer_column,
    read_csv_answer_key,
)
from src.algorithm.evaluation.scoring_explanation import ScoringExplanation
from src.tests.utils import run_entry_point

SAMPLE_DIR = Path("samples/2-omr-marker")


def test_explanation_columns_follow_marking_features() -> None:
    plain = ScoringExplanation(
        has_custom_marking=False, has_conditional_sets=False, show_streak=False
    )
    full = ScoringExplanation(
        has_custom_marking=True, has_conditional_sets=True, show_streak=True
    )

    plain_headers = [column.header for column in plain.table.columns]
    full_headers = [column.header for column in full.table.columns]

    assert plain_headers == [
        "Question",
        "Marked",
        "Answer(s)",
        "Verdict",
        "Delta",
        "Score",
    ]
    assert full_headers == [
        "Marking Scheme",
        *plain_headers,
        "Set Mapping",
        "Streak",
    ]


def test_answer_column_formats() -> None:
    assert parse_answer_column("A") == "A"
    assert parse_answer_column("A, B") == ["A", "B"]
    assert parse_answer_column('[["A", 2], ["B", 1]]') == [["A", 2], ["B", 1]]


def test_answer_column_refuses_python_literal_syntax() -> None:
    with pytest.raises(json.JSONDecodeError):
        parse_answer_column("[['A', 2], ['B', 1]]")


def test_csv_answer_key_strips_questions(tmp_path: Path) -> None:
    csv_path = tmp_path / "answer_key.csv"
    csv_path.write_text(' q1 ,A\nq2,"B,C"\n')

    questions, answers = read_csv_answer_key(csv_path)

    assert questions == ["q1", "q2"]
    assert answers == ["A", ["B", "C"]]


def test_explanation_csv_exports_without_printing(tmp_path: Path) -> None:
    sample_copy = tmp_path / "sample"
    shutil.copytree(
        SAMPLE_DIR, sample_copy, ignore=shutil.ignore_patterns("ScanBatch2")
    )
    evaluation_path = sample_copy / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text())
    evaluation["outputs_configuration"]["should_explain_scoring"] = False
    evaluation_path.write_text(json.dumps(evaluation))

    run_entry_point(sample_copy, tmp_path / "outputs")

    exported = sorted((tmp_path / "outputs").rglob("Evaluations/*.csv"))
    assert [path.stem for path in exported] == ["camscanner-1"]
    assert {"Question", "Marked", "Verdict"} <= set(pd.read_csv(exported[0]).columns)
