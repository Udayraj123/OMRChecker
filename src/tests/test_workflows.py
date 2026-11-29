# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest


def test_workflows_do_not_install_removed_requirements_files() -> None:
    workflows_dir = Path(".github/workflows")
    removed_files = ("requirements.txt", "requirements.dev.txt")

    offenders = {
        workflow_path: removed_file
        for workflow_path in workflows_dir.glob("*.yml")
        for removed_file in removed_files
        if removed_file in workflow_path.read_text()
    }

    assert offenders == {}


@pytest.mark.parametrize(
    "workflow_name",
    ["pre-commit.yml", "pyright.yml", "test.yml"],
)
def test_workflows_include_optional_dependencies(workflow_name: str) -> None:
    workflow = (Path(".github/workflows") / workflow_name).read_text()

    assert 'include-optional-dependencies: "true"' in workflow
