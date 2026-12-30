# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.core.metrics.registry import RunMetrics
from src.core.metrics.telemetry import RunTelemetry
from src.core.run_log.span_ids import assign_unique_span_ids
from src.core.run_log.trace import EventTrace


def test_assign_unique_span_ids_keeps_start_finish_pairs_across_reuse() -> None:
    events = [
        {"kind": "a", "status": "started", "span_id": "span-0"},
        {"kind": "a", "status": "finished", "span_id": "span-0"},
        {"kind": "b", "status": "started", "span_id": "span-0"},
        {
            "kind": "b.child",
            "status": "finished",
            "span_id": "span-1",
            "parent_id": "span-0",
        },
        {"kind": "b", "status": "finished", "span_id": "span-0"},
    ]
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"u-{counter}"

    remapped = assign_unique_span_ids(events, next_id=next_id)
    assert remapped[0]["span_id"] == "u-1"
    assert remapped[1]["span_id"] == "u-1"
    assert remapped[2]["span_id"] == "u-2"
    assert remapped[3]["parent_id"] == "u-2"
    assert remapped[4]["span_id"] == "u-2"
    assert remapped[0]["span_id"] != remapped[2]["span_id"]


def test_telemetry_append_assigns_globally_unique_span_ids() -> None:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(2, run_id="uniq")
    for sheet in ("a.jpg", "b.jpg"):
        file_span = telemetry.mark_sheet_started(sheet_id=sheet)
        local = EventTrace(sheet_id=sheet)
        with local.open_span("omr.file.read_image"):
            local.add_instant_event(
                "omr.file.detection.bubbles_threshold",
                field_id="q1",
                attrs={"phase": "detect"},
            )
        fixed = []
        for event in local.get_events():
            item = dict(event)
            if item.get("parent_id") is None:
                item["parent_id"] = file_span
            fixed.append(item)
        telemetry.append_events(fixed)
        telemetry.mark_sheet_finished(
            "Results", 0.01, sheet_id=sheet, span_id=file_span
        )
    telemetry.run_closed()
    started_ids = [
        event["span_id"]
        for event in telemetry.get_events()
        if event.get("status") == "started"
    ]
    assert len(started_ids) == len(set(started_ids))


def test_span_id_map_persists_across_chunk_flushes() -> None:
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"u-{counter}"

    span_id_map: dict[str, str] = {}
    first = assign_unique_span_ids(
        [{"kind": "a", "status": "started", "span_id": "t-0"}],
        next_id=next_id,
        span_id_map=span_id_map,
    )
    second = assign_unique_span_ids(
        [
            {
                "kind": "a.child",
                "status": "finished",
                "span_id": "t-1",
                "parent_id": "t-0",
            },
            {"kind": "a", "status": "finished", "span_id": "t-0"},
        ],
        next_id=next_id,
        span_id_map=span_id_map,
    )
    assert first[0]["span_id"] == "u-1"
    assert second[0]["parent_id"] == "u-1"
    assert second[1]["span_id"] == "u-1"
    assert span_id_map == {}


def test_event_trace_live_sink_publishes_every_event_immediately() -> None:
    published: list[list[dict[str, object]]] = []
    trace = EventTrace(sheet_id="a.jpg", live_sink=published.append)
    with trace.open_span("omr.file.read_image"):
        assert len(published) == 1
        assert published[0][0]["kind"] == "omr.file.read_image"
        assert published[0][0]["status"] == "started"
    assert len(published) == 2
    assert published[1][0]["status"] == "finished"
    trace.add_instant_event(
        "omr.file.process.located",
        attrs={"bay": "detect", "junction": "detection"},
    )
    assert len(published) == 3
    assert published[2][0]["kind"] == "omr.file.process.located"
    assert [event["kind"] for chunk in published for event in chunk] == [
        event["kind"] for event in trace.get_events()
    ]


def test_event_trace_extend_does_not_collide_with_existing_spans() -> None:
    trace = EventTrace(sheet_id="sheet.jpg")
    with trace.open_span("omr.file.read_image") as read_id:
        assert read_id.startswith("tspan-")
    foreign = EventTrace()
    with foreign.open_span("omr.file.detection") as det_id:
        foreign.add_instant_event(
            "omr.file.detection.bubbles_threshold",
            parent_id=det_id,
            field_id="q1",
        )
    trace.merge_events(foreign.get_events())
    kind_by_span: dict[str, str] = {}
    for event in trace.get_events():
        span_id = str(event["span_id"])
        kind = str(event["kind"])
        prior = kind_by_span.get(span_id)
        assert prior is None or prior == kind
        kind_by_span[span_id] = kind
    kinds = [event["kind"] for event in trace.get_events()]
    assert "omr.file.read_image" in kinds
    assert "omr.file.detection" in kinds


def test_event_trace_merge_events_respects_enabled_gate() -> None:
    quiet = EventTrace(sheet_id="quiet.jpg", enabled=False)
    foreign = EventTrace()
    with foreign.open_span("omr.file.detection"):
        pass
    quiet.merge_events(foreign.get_events())
    assert quiet.get_events() == []
