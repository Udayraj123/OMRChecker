# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest

from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.processors.constants import FieldDetectionType
from src.tests.architecture.conventions import (
    FIELD_TYPE_PROVIDER_REGISTRIES,
    collect_contract_violations,
    collect_plugin_layout_violations,
    collect_plugin_naming_violations,
    collect_registry_parity_violations,
)

BAD_PLUGIN_ROOT = Path("src/tests/architecture/fixtures")
BAD_PLUGIN_NAME = "bad_plugin"
BAD_IMPORT_PREFIX = "src.tests.architecture.fixtures"


def test_bad_fixture_fails_plugin_layout() -> None:
    violations = collect_plugin_layout_violations(BAD_PLUGIN_NAME, root=BAD_PLUGIN_ROOT)
    assert violations, "expected layout violations for deliberate bad fixture"


def test_bad_fixture_fails_contracts() -> None:
    violations = collect_contract_violations(
        BAD_PLUGIN_NAME, import_prefix=BAD_IMPORT_PREFIX
    )
    assert violations, "expected contract violations for deliberate bad fixture"


@pytest.mark.parametrize("registry_name", sorted(FIELD_TYPE_PROVIDER_REGISTRIES))
def test_missing_provider_entry_fails_parity(
    monkeypatch: pytest.MonkeyPatch, registry_name: str
) -> None:
    registry = dict(getattr(TemplateFileRunner, registry_name))
    registry.pop(FieldDetectionType.OCR)
    monkeypatch.setattr(TemplateFileRunner, registry_name, registry)

    assert collect_registry_parity_violations(), "expected a parity violation"


def test_bad_fixture_fails_naming() -> None:
    violations = collect_plugin_naming_violations(BAD_PLUGIN_NAME, root=BAD_PLUGIN_ROOT)
    assert violations, "expected naming violations for deliberate bad fixture"
