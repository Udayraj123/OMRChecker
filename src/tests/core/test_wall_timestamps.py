# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Wall-clock ``ts`` on run_events (factory3d scrub clock)."""

from __future__ import annotations

import re

from src.core.metrics.registry import RunMetrics
from src.core.metrics.telemetry import RunTelemetry
from src.core.run_log.timestamps import wall_timestamp_iso
from src.core.run_log.trace import EventTrace

_ISO_Z_MS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")


def test_wall_timestamp_iso_shape() -> None:
    stamp = wall_timestamp_iso()
    assert _ISO_Z_MS.match(stamp), stamp


def test_event_trace_stamps_emit_time() -> None:
    trace = EventTrace(enabled=True, sheet_id="a.jpg")
    with trace.open_span("omr.file.detection.bubbles", field_id="q1"):
        pass
    events = trace.get_events()
    assert events
    for event in events:
        assert isinstance(event["ts"], str)
        assert _ISO_Z_MS.match(str(event["ts"])), event["ts"]


def test_telemetry_preserves_caller_ts() -> None:
    telemetry = RunTelemetry(RunMetrics())
    fixed = "2020-01-02T03:04:05.678Z"
    telemetry.append_events(
        [
            {
                "kind": "omr.test",
                "status": "started",
                "span_id": "s-fixed",
                "ts": fixed,
            },
        ],
    )
    assert telemetry.get_events()[0]["ts"] == fixed


def test_telemetry_stamps_lifecycle_events() -> None:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(1, run_id="wall-ts")
    span = telemetry.mark_sheet_started(sheet_id="one.jpg")
    telemetry.mark_sheet_finished(
        "Results",
        0.01,
        sheet_id="one.jpg",
        span_id=span,
        output_path="CheckedOMRs/one.jpg",
    )
    telemetry.run_closed()
    events = telemetry.get_events()
    assert events
    for event in events:
        assert isinstance(event.get("ts"), str), event
        assert _ISO_Z_MS.match(str(event["ts"])), event["ts"]
    assert max(str(e["ts"]) for e in events) == str(events[-1]["ts"])
