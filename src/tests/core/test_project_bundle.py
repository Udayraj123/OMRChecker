# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

from src.core.project_bundle import (
    PROJECT_EVALUATION_NAME,
    PROJECT_TEMPLATE_NAME,
    collect_project_bundle_issues,
    project_has_config,
    project_has_evaluation,
)


def test_missing_template_is_an_issue() -> None:
    issues = collect_project_bundle_issues(["config.json", "sheet.jpg"])
    assert len(issues) == 1
    assert issues[0].path == PROJECT_TEMPLATE_NAME


def test_sample_layouts_have_no_structural_issues() -> None:
    for sample in (
        Path("samples/1-mobile-camera"),
        Path("samples/2-omr-marker"),
        Path("samples/3-answer-key/using-image-grouping"),
    ):
        names = [path.name for path in sample.iterdir() if path.is_file()]
        assert collect_project_bundle_issues(names) == []
        assert (PROJECT_TEMPLATE_NAME in names) is True


def test_evaluation_and_config_flags() -> None:
    names = ["template.json", "evaluation.json"]
    assert project_has_evaluation(names) is True
    assert project_has_config(names) is False
    assert PROJECT_EVALUATION_NAME in names
