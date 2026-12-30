# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

from src.core.metrics.registry import RunMetrics
from src.core.metrics.telemetry import RunTelemetry
from src.core.run_log.events import project_run_events
from src.schemas.defaults import CONFIG_DEFAULTS
from src.tests.core.test_run_metrics import GOLDEN_TEXT, scripted_run
from src.tests.typed_access import as_dict
from src.utils.logging_context import get_logging_context
from src.utils.sheet_context import SheetContext


def test_facade_render_matches_registry_golden_text() -> None:
    registry = scripted_run()
    telemetry = RunTelemetry(registry)
    assert telemetry.render_prometheus() == GOLDEN_TEXT
    assert telemetry.get_snapshot() == registry.get_snapshot()


def test_facade_forwards_run_lifecycle_to_an_injectable_registry() -> None:
    registry = RunMetrics()
    telemetry = RunTelemetry(registry)
    telemetry.run_started(2, run_id="lifecycle")
    telemetry.mark_sheet_started(sheet_id="one.jpg")
    telemetry.mark_sheet_finished(
        "Results",
        0.1,
        sheet_id="one.jpg",
        output_path="CheckedOMRs/one.jpg",
    )
    telemetry.run_closed()
    text = telemetry.render_prometheus()
    assert "omr_run_sheets_planned 2\n" in text
    assert "omr_run_active 0\n" in text
    assert 'omr_sheets_processed_total{destination="Results"} 1\n' in text
    projected = project_run_events(telemetry.get_events())
    snapshot = telemetry.get_snapshot()
    assert {key: projected[key] for key in snapshot} == snapshot
    kinds = [event["kind"] for event in telemetry.get_events()]
    assert "omr.file.process.located" in kinds
    routed = next(
        event
        for event in telemetry.get_events()
        if event["kind"] == "omr.file.process.routed"
    )
    assert "output_path" not in routed
    assert "destination" not in routed
    assert as_dict(routed["attrs"])["output_path"] == "CheckedOMRs/one.jpg"
    assert as_dict(routed["attrs"])["destination"] == "Results"


def test_sheet_context_defaults_sheet_id_from_file_name() -> None:
    sheet = Path("samples/1-mobile-camera/MobileCamera/sheet1.jpg")
    context = SheetContext.create_for_file(sheet, CONFIG_DEFAULTS)
    assert context.sheet_id == "sheet1.jpg"
    assert get_logging_context()["sheet_id"] is None
