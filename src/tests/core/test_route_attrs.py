# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Routed chute attrs for factory3d (diagnosis / multi-mark reasons)."""

from __future__ import annotations

from types import SimpleNamespace

from src.core.metrics.registry import RunMetrics
from src.core.metrics.telemetry import RunTelemetry
from src.core.run_log.route_attrs import (
    route_attrs_for_processed,
    route_attrs_for_unhandled_exception,
)
from src.core.sheet_diagnosis import SheetDiagnosis
from src.core.sheet_result import SheetResult
from src.tests.typed_access import as_dict


def test_route_attrs_ok_results() -> None:
    processed = SimpleNamespace(
        result=SheetResult(
            file_id="a.jpg",
            response={},
            raw_response={},
            is_multi_marked=False,
            is_identifier_multi_marked=False,
        )
    )
    attrs = as_dict(
        route_attrs_for_processed(processed, "Results")  # type: ignore[arg-type]
    )
    assert attrs["route_reason"] == "ok"
    assert attrs["is_multi_marked"] is False
    assert "diagnosis_code" not in attrs


def test_route_attrs_errors_include_diagnosis() -> None:
    diagnosis = SheetDiagnosis(
        stage="preprocess.CropPage",
        code="PAGE_NOT_FOUND",
        message="Paper boundary not found",
        suggested_actions=["Raise show_image_level"],
        details={"preprocessor": "CropPage"},
    )
    processed = SimpleNamespace(
        result=SheetResult(
            file_id="bad.jpg",
            response={},
            raw_response={},
            error_code=1,
            diagnosis=diagnosis,
        )
    )
    attrs = as_dict(
        route_attrs_for_processed(processed, "Errors")  # type: ignore[arg-type]
    )
    assert attrs["route_reason"] == "PAGE_NOT_FOUND"
    assert attrs["diagnosis_code"] == "PAGE_NOT_FOUND"
    assert attrs["diagnosis_stage"] == "preprocess.CropPage"
    assert attrs["error_code"] == 1
    assert attrs["diagnosis_details"]["preprocessor"] == "CropPage"


def test_route_attrs_multimarked_reason() -> None:
    processed = SimpleNamespace(
        result=SheetResult(
            file_id="mm.jpg",
            response={},
            raw_response={},
            is_multi_marked=True,
            is_identifier_multi_marked=True,
        ),
        field_id_to_interpretation={
            "q1": SimpleNamespace(is_multi_marked=True),
            "q2": SimpleNamespace(is_multi_marked=False),
            "q9": SimpleNamespace(is_multi_marked=True),
        },
    )
    attrs = as_dict(
        route_attrs_for_processed(processed, "MultiMarked")  # type: ignore[arg-type]
    )
    assert attrs["route_reason"] == "identifier_multi_marked"
    assert attrs["is_identifier_multi_marked"] is True
    assert attrs["multi_marked_field_ids"] == ["q1", "q9"]


def test_telemetry_mark_sheet_finished_embeds_route_attrs() -> None:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(1, run_id="route-attrs")
    span = telemetry.mark_sheet_started(sheet_id="one.jpg")
    telemetry.mark_sheet_finished(
        "Errors",
        0.05,
        sheet_id="one.jpg",
        span_id=span,
        output_path="ErrorFiles/one.jpg",
        route_attrs=route_attrs_for_unhandled_exception(exc_type="RuntimeError"),
    )
    routed = next(
        event
        for event in telemetry.get_events()
        if event["kind"] == "omr.file.process.routed"
    )
    assert as_dict(routed["attrs"])["route_reason"] == "unhandled_exception"
    assert as_dict(routed["attrs"])["diagnosis_code"] == "UNHANDLED_EXCEPTION"
    assert as_dict(routed["attrs"])["exception_type"] == "RuntimeError"
    located = next(
        event
        for event in telemetry.get_events()
        if event["kind"] == "omr.file.process.located"
        and as_dict(event.get("attrs") or {}).get("bay") == "Errors"
    )
    assert as_dict(located["attrs"])["route_reason"] == "unhandled_exception"
