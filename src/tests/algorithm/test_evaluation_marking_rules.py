# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Scoring rules for conditional sets, streak schemes and mark values."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from dotmap import DotMap

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.utils.exceptions import InputConfigurationError

QUESTIONS = ["q1", "q2", "q3", "q4"]
ALL_CORRECT = dict.fromkeys(QUESTIONS, "A")


def flat_marking(correct) -> dict:
    return {"correct": correct, "incorrect": 0, "unmarked": 0}


def local_evaluation(marking_schemes: dict) -> dict:
    return {
        "source_type": "local",
        "options": {"questions_in_order": QUESTIONS, "answers_in_order": ["A"] * 4},
        "marking_schemes": marking_schemes,
    }


def conditional_set(name: str, marking_schemes: dict, **extra) -> dict:
    evaluation = local_evaluation(marking_schemes) | extra
    matcher = {"formatString": "{version}", "matchRegex": f"^{name}$"}
    return {"name": name, "matcher": matcher, "evaluation": evaluation}


def build_config(evaluation_json: dict, evaluations_dir=Path("parent")):
    template = SimpleNamespace(
        global_empty_val="", get_evaluations_dir=lambda: evaluations_dir
    )
    tuning_config = DotMap({"outputs": {"filter_out_multimarked_files": False}})
    return EvaluationConfig.create_from_mapping(
        evaluation_json, template, tuning_config
    )


def score_sheet(config, version: str = "") -> float:
    response = ALL_CORRECT | {"version": version}
    sheet_config = config.get_evaluation_config_for_response(response, Path("a.png"))
    return evaluate_concatenated_response(response, sheet_config)[0]


def test_one_set_does_not_leak_into_the_next() -> None:
    drawn_score = {"enabled": True, "position": [1, 1], "score_format_string": "A"}
    evaluation_json = local_evaluation({"DEFAULT": flat_marking(1)})
    evaluation_json["conditional_sets"] = [
        conditional_set(
            "A",
            {
                "DEFAULT": flat_marking(1),
                "TOP": {"questions": ["q1..2"], "marking": flat_marking(10)},
            },
            outputs_configuration={"draw_score": drawn_score},
        ),
        conditional_set("B", {"DEFAULT": flat_marking(1)}),
    ]

    config = build_config(evaluation_json)

    assert score_sheet(config, "B") == 4
    assert not config.default_evaluation_config.draw_score["enabled"]
    assert not config.set_name_to_config["B"].draw_score["enabled"]


def test_set_scheme_overrides_part_of_a_parent_section() -> None:
    parent_section = {"questions": ["q1..4"], "marking": flat_marking(2)}
    child_section = {"questions": ["q1..2"], "marking": flat_marking(10)}
    evaluation_json = local_evaluation(
        {"DEFAULT": flat_marking(1), "PARENT": parent_section}
    )
    evaluation_json["conditional_sets"] = [
        conditional_set("A", {"DEFAULT": flat_marking(1), "CHILD": child_section})
    ]

    assert score_sheet(build_config(evaluation_json), "A") == 10 + 10 + 2 + 2


@pytest.mark.parametrize(
    "marking_type", ["verdict_level_streak", "section_level_streak"]
)
def test_streak_longer_than_marks_keeps_the_last_mark(marking_type) -> None:
    streak_section = {
        "marking_type": marking_type,
        "questions": ["q1..4"],
        "marking": flat_marking([1, 2, 3]),
    }
    evaluation_json = local_evaluation(
        {"DEFAULT": flat_marking(1), "STREAK": streak_section}
    )

    assert score_sheet(build_config(evaluation_json)) == 1 + 2 + 3 + 3


@pytest.mark.parametrize("bad_mark", ["abc1", "1/0", "1x"])
def test_malformed_mark_string_is_a_configuration_error(bad_mark) -> None:
    with pytest.raises(InputConfigurationError):
        build_config(local_evaluation({"DEFAULT": flat_marking(bad_mark)}))


@pytest.mark.parametrize("good_mark", ["1", "-1", "1.5", "3/4", "-1/3", 2.5])
def test_numeric_mark_strings_are_accepted(good_mark) -> None:
    build_config(local_evaluation({"DEFAULT": flat_marking(good_mark)}))


def test_explanation_csv_goes_to_the_folder_it_is_given(tmp_path) -> None:
    evaluation_json = local_evaluation({"DEFAULT": flat_marking(1)})
    evaluation_json["outputs_configuration"] = {"should_export_explanation_csv": True}
    config = build_config(evaluation_json)
    sheet_config = config.get_evaluation_config_for_response(ALL_CORRECT, Path("a.png"))
    evaluate_concatenated_response(ALL_CORRECT, sheet_config)

    sheet_config.export_explanation_csv(Path("a.png"), tmp_path)

    assert (tmp_path / "a.csv").exists()
