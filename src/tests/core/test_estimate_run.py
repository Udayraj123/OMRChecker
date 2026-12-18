# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
from typing import override

import pytest

from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate
from src.algorithm.template.detection.ocr.estimate import OCRRunEstimate
from src.algorithm.template.template import Template
from src.core.estimate_run import estimate_run
from src.processors.constants import FieldDetectionType
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.runtime_profile import (
    RuntimeKind,
    capabilities_for,
    use_runtime_capabilities,
)

BUBBLES_TEMPLATE = Path("samples/3-answer-key/weighted-answers/template.json")
OCR_TEMPLATE = Path("samples/experimental/5-ocr/template.json")


def load_template(template_path: Path) -> Template:
    return Template(template_path, CONFIG_DEFAULTS)


def stub_ocr_environment(
    monkeypatch: pytest.MonkeyPatch, missing_modules: list[str], compute_device: str
) -> None:
    monkeypatch.setattr(
        OCRRunEstimate, "find_missing_modules", lambda _self: missing_modules
    )
    monkeypatch.setattr(
        OCRRunEstimate, "get_compute_device", lambda _self: compute_device
    )


def test_bubble_only_run_needs_no_optional_modules() -> None:
    template = load_template(BUBBLES_TEMPLATE)

    run_estimate = estimate_run(template, sheet_count=4)

    assert run_estimate.sheet_count == 4
    assert run_estimate.missing_modules == ()
    assert run_estimate.warmup_seconds == 0.0
    [bubbles_estimate] = run_estimate.field_type_estimates
    assert bubbles_estimate.field_count == len(template.all_fields)
    assert run_estimate.total_seconds == pytest.approx(
        4 * run_estimate.seconds_per_sheet
    )


def test_ocr_warmup_is_paid_once_per_run(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_ocr_environment(monkeypatch, missing_modules=[], compute_device="cpu")
    template = load_template(OCR_TEMPLATE)

    run_estimate = estimate_run(template, sheet_count=10)

    assert run_estimate.warmup_seconds > 0
    assert run_estimate.total_seconds == pytest.approx(
        run_estimate.warmup_seconds + 10 * run_estimate.seconds_per_sheet
    )


def test_missing_ocr_module_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    stub_ocr_environment(monkeypatch, missing_modules=["easyocr"], compute_device="cpu")
    template = load_template(OCR_TEMPLATE)

    run_estimate = estimate_run(template, sheet_count=1)

    ocr_estimate = next(
        estimate
        for estimate in run_estimate.field_type_estimates
        if estimate.field_detection_type == FieldDetectionType.OCR
    )
    assert ocr_estimate.missing_modules == ("easyocr",)
    assert "easyocr" in run_estimate.missing_modules


# CLI enabled/default behavior reuses configured cases in test_all_samples.py.
def test_unimportable_required_module_is_missing() -> None:
    class UnavailableRunEstimate(FieldTypeRunEstimate):
        required_modules = ("json", "module_that_is_not_installed_anywhere")

        @override
        def estimate_field_seconds(self, _field, _compute_device) -> float:
            return 0.0

    assert UnavailableRunEstimate().find_missing_modules() == [
        "module_that_is_not_installed_anywhere"
    ]


def test_pyodide_profile_reports_runtime_ocr_gap() -> None:
    estimate = OCRRunEstimate()
    with use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)):
        missing = estimate.find_missing_modules()
    assert "runtime:ocr" in missing
