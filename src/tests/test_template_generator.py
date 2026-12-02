# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json

import pytest

from src.core.estimate_run import estimate_run
from src.core.template_generator import generate_bubble_template
from src.core.template_preview import load_template
from src.utils.exceptions import InputConfigurationError
from src.utils.validations import validate_template_json


def test_generate_bubble_template_splits_columns(tmp_path) -> None:
    template = generate_bubble_template(
        question_count=25,
        questions_per_column=10,
        bubble_field_type="QTYPE_MCQ4",
    )
    assert len(template["fieldBlocks"]) == 3
    labels = [
        label
        for block in template["fieldBlocks"].values()
        for label in block["fieldLabels"]
    ]
    assert labels == [f"q{i}" for i in range(1, 26)]
    validate_template_json(template, tmp_path / "template.json")


def test_generate_bubble_template_loads_layout(tmp_path) -> None:
    template = generate_bubble_template(question_count=5, questions_per_column=5)
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template))
    loaded = load_template(path, None)
    run_estimate = estimate_run(loaded, sheet_count=1)
    assert sum(item.field_count for item in run_estimate.field_type_estimates) == 5


def test_generate_rejects_unknown_type() -> None:
    with pytest.raises(InputConfigurationError, match="Unknown bubbleFieldType"):
        generate_bubble_template(bubble_field_type="NOT_A_TYPE")
