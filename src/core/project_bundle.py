# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Local OMR project folder layout (samples / PWA): validate names without I/O side effects."""

from __future__ import annotations

from dataclasses import dataclass

PROJECT_TEMPLATE_NAME = "template.json"
PROJECT_CONFIG_NAME = "config.json"
PROJECT_EVALUATION_NAME = "evaluation.json"

PROJECT_JSON_NAMES = frozenset(
    {
        PROJECT_TEMPLATE_NAME,
        PROJECT_CONFIG_NAME,
        PROJECT_EVALUATION_NAME,
    }
)


@dataclass(frozen=True)
class ProjectBundleIssue:
    path: str
    message: str

    def to_json(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


def project_file_names(names: list[str]) -> list[str]:
    return sorted(names, key=lambda name: name)


def collect_project_bundle_issues(file_names: list[str]) -> list[ProjectBundleIssue]:
    """Structural checks for a project directory listing (files only, no recursion)."""
    names = set(file_names)
    issues: list[ProjectBundleIssue] = []
    if PROJECT_TEMPLATE_NAME not in names:
        issues.append(
            ProjectBundleIssue(
                PROJECT_TEMPLATE_NAME,
                "required project file is missing",
            )
        )
    return issues


def project_has_evaluation(file_names: list[str]) -> bool:
    return PROJECT_EVALUATION_NAME in set(file_names)


def project_has_config(file_names: list[str]) -> bool:
    return PROJECT_CONFIG_NAME in set(file_names)
