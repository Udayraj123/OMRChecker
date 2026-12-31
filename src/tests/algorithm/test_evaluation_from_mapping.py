# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Path-free EvaluationConfig.create_from_mapping for local answer keys."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.algorithm.template.template import Template
from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import open_config_with_defaults

GROUPING_DIR = Path("samples/3-answer-key/using-image-grouping")


@pytest.fixture
def grouping_template() -> Template:
    tuning = open_config_with_defaults(
        GROUPING_DIR / "config.json",
        {"outputMode": "default", "debug": False},
    )
    return Template(GROUPING_DIR / "template.json", tuning)


def test_from_mapping_scores_local_key_without_path(
    grouping_template: Template,
) -> None:
    evaluation_json = json.loads(
        (GROUPING_DIR / "evaluation.json").read_text(encoding="utf-8")
    )
    config = EvaluationConfig.create_from_mapping(
        evaluation_json,
        grouping_template,
        grouping_template.tuning_config,
    )
    response = dict.fromkeys(config.default_evaluation_config.questions_in_order, "A")
    sheet_config = config.get_evaluation_config_for_response(
        response, Path("sheet.jpg")
    )
    score, meta = evaluate_concatenated_response(response, sheet_config)
    assert isinstance(score, float)
    assert meta["explanation_rows"][0][0] in {"Question", "Marking Scheme"}


def test_from_mapping_refuses_csv_without_curr_dir(grouping_template: Template) -> None:
    with pytest.raises(InputConfigurationError, match="curr_dir"):
        EvaluationConfig.create_from_mapping(
            {
                "source_type": "csv",
                "options": {"answer_key_csv_path": "answer_key.csv"},
                "marking_schemes": {
                    "DEFAULT": {"correct": "1", "incorrect": "0", "unmarked": "0"}
                },
            },
            grouping_template,
            grouping_template.tuning_config,
        )
