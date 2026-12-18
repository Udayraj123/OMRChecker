# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from src.algorithm.template.detection.base.metrics import FieldTypeMetrics
from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.processors.constants import FieldDetectionType
from src.tests.architecture.conventions import (
    collect_contract_violations,
    collect_plugin_layout_violations,
    collect_plugin_naming_violations,
    collect_registry_parity_violations,
)

if TYPE_CHECKING:
    import pytest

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


def test_missing_field_reader_fails_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    readers = dict(TemplateFileRunner.field_readers)
    readers.pop(FieldDetectionType.OCR)
    monkeypatch.setattr(TemplateFileRunner, "field_readers", readers)

    assert collect_registry_parity_violations(), "expected a parity violation"


def test_wrong_estimate_class_fails_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    readers = dict(TemplateFileRunner.field_readers)
    spec = readers[FieldDetectionType.OCR]
    readers[FieldDetectionType.OCR] = dataclasses.replace(
        spec, run_estimate=FieldTypeMetrics
    )
    monkeypatch.setattr(TemplateFileRunner, "field_readers", readers)

    violations = collect_registry_parity_violations()
    assert any("run_estimate" in violation for violation in violations), violations


def test_wrong_field_class_fails_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    readers = dict(TemplateFileRunner.field_readers)
    spec = readers[FieldDetectionType.OCR]
    readers[FieldDetectionType.OCR] = dataclasses.replace(
        spec, field_class=FieldTypeMetrics
    )
    monkeypatch.setattr(TemplateFileRunner, "field_readers", readers)

    violations = collect_registry_parity_violations()
    assert any("field_class" in violation for violation in violations), violations


def test_bad_fixture_fails_naming() -> None:
    violations = collect_plugin_naming_violations(BAD_PLUGIN_NAME, root=BAD_PLUGIN_ROOT)
    assert violations, "expected naming violations for deliberate bad fixture"
