# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from pathlib import Path

from src.utils.parsing import template_mapping_with_defaults
from src.utils.validations import collect_template_schema_issues


def test_valid_sample_template_has_no_issues() -> None:
    template = template_mapping_with_defaults(
        json.loads(
            Path("samples/1-mobile-camera/template.json").read_text(encoding="utf-8")
        )
    )
    assert collect_template_schema_issues(template) == []


def test_invalid_template_returns_structured_issues() -> None:
    issues = collect_template_schema_issues({"bubbleDimensions": [10, 10]})
    assert issues
    paths = [path for path, _message in issues]
    assert any(
        "templateDimensions" in path or path == "templateDimensions" for path in paths
    )
