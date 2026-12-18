# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.algorithm.evaluation.evaluation_config_for_set import EvaluationConfigForSet
from src.schemas.constants import SCHEMA_VERDICTS_IN_ORDER


def _config_with_format_strings(
    *, score_format: str, answers_format: str
) -> EvaluationConfigForSet:
    config = object.__new__(EvaluationConfigForSet)
    config.draw_score = {
        "enabled": True,
        "position": [10, 10],
        "score_format_string": score_format,
        "size": 1.0,
    }
    config.draw_answers_summary = {
        "enabled": True,
        "position": [10, 40],
        "answers_summary_format_string": answers_format,
        "size": 1.0,
    }
    config.schema_verdict_counts = dict.fromkeys(SCHEMA_VERDICTS_IN_ORDER, 0)
    config.format_response_fields = {}
    return config


def test_score_format_includes_omr_response_fields() -> None:
    config = _config_with_format_strings(
        score_format="Score:{score} Roll:{Roll}",
        answers_format="C:{correct}",
    )
    config.validate_format_strings()
    config.format_response_fields = {"Roll": "A12"}
    text, *_ = config.get_formatted_score(7.5)
    assert text == "Score:7.5 Roll:A12"


def test_answers_summary_includes_omr_response_fields() -> None:
    config = _config_with_format_strings(
        score_format="Score:{score}",
        answers_format="{correct}/{incorrect} Set:{set_code}",
    )
    config.validate_format_strings()
    config.schema_verdict_counts["correct"] = 3
    config.schema_verdict_counts["incorrect"] = 1
    config.format_response_fields = {"set_code": "B"}
    text, *_ = config.get_formatted_answers_summary()
    assert text == "3/1 Set:B"


def test_missing_response_field_formats_empty() -> None:
    config = _config_with_format_strings(
        score_format="Roll:{Roll}",
        answers_format="{missing}",
    )
    config.validate_format_strings()
    score_text, *_ = config.get_formatted_score(1)
    answers_text, *_ = config.get_formatted_answers_summary()
    assert score_text == "Roll:"
    assert answers_text == ""
