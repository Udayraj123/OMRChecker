# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import gzip
import json
from typing import TYPE_CHECKING, cast

from src.core.metrics.registry import RunMetrics
from src.core.metrics.telemetry import RunTelemetry
from src.core.run_log.event_values import int_value
from src.core.run_log.events import (
    KIND_DIRECTORY_PROCESS,
    KIND_FILE_PROCESS,
    KIND_FILE_ROUTED,
    project_field_op_counts,
    project_field_op_duration_histogram,
    project_hierarchy,
    project_run_events,
    read_run_events,
    write_run_events,
)
from src.core.run_log.kinds import (
    KIND_FILE_DETECTION,
    KIND_FILE_THRESHOLD_CALCULATION,
    STATUS_FINISHED,
    detection_kind,
    interpretation_kind,
)
from src.core.run_log.topology import COARSE_SHEET_TOPOLOGY
from src.processors.constants import FieldDetectionType
from src.tests.core.test_field_type_metrics import run_sample_with_outputs
from src.tests.core.test_run_metrics import GOLDEN_TEXT
from src.tests.typed_access import as_dict
from src.visualizers.playback import open_playback
from src.visualizers.plugins.factory3d_v1 import default_factory_plugin
from src.visualizers.plugins.pipeline_v1 import default_pipeline_plugin

if TYPE_CHECKING:
    from pathlib import Path


def scripted_telemetry() -> RunTelemetry:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(4, run_id="run-test")
    for sheet_id, destination, seconds in [
        ("a.jpg", "Results", 0.03),
        ("b.jpg", "MultiMarked", 0.5),
        ("c.jpg", "Errors", 12.0),
    ]:
        span_id = telemetry.mark_sheet_started(sheet_id=sheet_id)
        telemetry.mark_sheet_finished(
            destination, seconds, sheet_id=sheet_id, span_id=span_id
        )
    telemetry.mark_sheet_started(sheet_id="d.jpg")
    return telemetry


def test_facade_keeps_prometheus_golden_text_while_recording_events() -> None:
    telemetry = scripted_telemetry()
    assert telemetry.render_prometheus() == GOLDEN_TEXT
    kinds = [event["kind"] for event in telemetry.get_events()]
    assert kinds[0] == KIND_DIRECTORY_PROCESS
    assert kinds.count(KIND_FILE_PROCESS) == 7
    assert kinds.count(KIND_FILE_ROUTED) == 3
    assert telemetry.get_events()[1]["sheet_id"] == "a.jpg"
    assert telemetry.run_id == "run-test"


def test_run_started_emits_parallelism_on_directory_process() -> None:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(
        10,
        run_id="parallel",
        processing={
            "max_parallel_workers": 8,
            "sheet_workers": 4,
            "max_parallel_fields": 1,
            "rendezvous_at_detect": True,
        },
    )
    started = telemetry.get_events()[0]
    assert started["kind"] == KIND_DIRECTORY_PROCESS
    assert started["sheets_planned"] == 10
    assert started["max_parallel_workers"] == 8
    assert started["sheet_workers"] == 4
    assert started["max_parallel_fields"] == 1
    assert started["rendezvous_at_detect"] is True
    projected = project_run_events(telemetry.get_events())
    assert projected["sheet_workers"] == 4
    assert projected["max_parallel_workers"] == 8
    assert projected["rendezvous_at_detect"] is True


def test_projection_matches_gauge_snapshot_at_end_of_scripted_run() -> None:
    telemetry = scripted_telemetry()
    telemetry.run_closed()
    projected = project_run_events(telemetry.get_events())
    snapshot = telemetry.get_snapshot()
    assert {key: projected[key] for key in snapshot} == snapshot
    assert projected["max_parallel_workers"] == 1
    assert projected["sheet_workers"] == 1
    started = telemetry.get_events()[0]
    assert started["kind"] == KIND_DIRECTORY_PROCESS
    assert started["max_parallel_workers"] == 1
    assert started["sheet_workers"] == 1
    assert started["max_parallel_fields"] == 1
    assert started["rendezvous_at_detect"] is False


def test_projection_respects_cursor() -> None:
    telemetry = scripted_telemetry()
    after_first_sheet = project_run_events(telemetry.get_events(), cursor=4)
    assert after_first_sheet["sheets_processed"] == {
        "Results": 1,
        "MultiMarked": 0,
        "Errors": 0,
    }
    assert after_first_sheet["in_flight"] == 0


def test_coarse_topology_has_source_bays_and_destination_sinks() -> None:
    node_list = cast("list[dict[str, str]]", COARSE_SHEET_TOPOLOGY["nodes"])
    nodes = {node["id"]: node["role"] for node in node_list}
    assert nodes["ingress"] == "source"
    assert nodes["split"] == "split"
    assert nodes["evaluate"] == "bay"
    assert nodes["Results"] == "sink"
    assert nodes["Errors"] == "sink"


def test_write_run_events_is_ndjson(tmp_path: Path) -> None:
    telemetry = scripted_telemetry()
    path = write_run_events(tmp_path, telemetry.get_events())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(telemetry.get_events())
    assert json.loads(lines[0])["kind"] == KIND_DIRECTORY_PROCESS
    assert read_run_events(path) == [json.loads(line) for line in lines]
    compressed = tmp_path / "run_events.ndjson.gz"
    compressed.write_bytes(gzip.compress(path.read_bytes()))
    assert read_run_events(compressed) == read_run_events(path)


def test_project_field_op_counts_by_phase() -> None:
    detect = detection_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    interpret = interpretation_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    events = [
        {"seq": 1, "kind": detect, "status": "finished", "field_id": "a"},
        {"seq": 2, "kind": detect, "status": "finished", "field_id": "b"},
        {
            "seq": 3,
            "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
            "status": "finished",
        },
        {"seq": 4, "kind": interpret, "status": "finished", "field_id": "a"},
        {
            "seq": 5,
            "kind": interpret,
            "status": "finished",
            "field_id": "c",
            "attrs": {"phase": "produce"},
        },
    ]
    assert project_field_op_counts(events) == {
        "detect": 2,
        "reduce": 1,
        "interpret": 1,
        "produce": 1,
        "analytics": 0,
    }


def test_project_field_op_duration_histogram_buckets() -> None:
    detect = detection_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    interpret = interpretation_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    events = [
        {
            "seq": 1,
            "kind": detect,
            "status": "finished",
            "field_id": "a",
            "duration_s": 0.0005,
        },
        {
            "seq": 2,
            "kind": detect,
            "status": "finished",
            "field_id": "b",
            "duration_s": 0.012,
        },
        {
            "seq": 3,
            "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
            "status": "finished",
            "duration_s": 0.04,
        },
        {
            "seq": 4,
            "kind": interpret,
            "status": "finished",
            "field_id": "a",
            "duration_s": 0.2,
        },
        {"seq": 5, "kind": interpret, "status": "finished", "field_id": "b"},
        {
            "seq": 6,
            "kind": interpret,
            "status": "finished",
            "field_id": "c",
            "duration_s": 2.0,
            "attrs": {"phase": "produce"},
        },
    ]
    hist = as_dict(project_field_op_duration_histogram(events))
    assert hist["detect"]["count"] == 2
    assert hist["detect"]["buckets"]["0.001"] == 1
    assert hist["detect"]["buckets"]["0.025"] == 1
    assert hist["reduce"]["count"] == 1
    assert hist["interpret"]["count"] == 1
    assert hist["produce"]["count"] == 1
    assert hist["produce"]["buckets"]["+Inf"] == 1


def test_project_hierarchy_lists_children_under_parent() -> None:
    events = [
        {
            "seq": 1,
            "kind": KIND_DIRECTORY_PROCESS,
            "status": "started",
            "span_id": "d",
        },
        {
            "seq": 2,
            "kind": KIND_FILE_PROCESS,
            "status": "started",
            "span_id": "f",
            "parent_id": "d",
        },
        {
            "seq": 3,
            "kind": KIND_FILE_DETECTION,
            "status": "started",
            "span_id": "det",
            "parent_id": "f",
        },
        {
            "seq": 4,
            "kind": KIND_FILE_DETECTION,
            "status": "finished",
            "span_id": "det",
            "parent_id": "f",
            "duration_s": 0.01,
        },
    ]
    top = project_hierarchy(events, parent_id=None)
    assert [node["span_id"] for node in top] == ["d"]
    under_file = project_hierarchy(events, parent_id="f")
    assert under_file[0]["kind"] == KIND_FILE_DETECTION
    assert under_file[0]["has_children"] is False


def test_folder_run_writes_run_events_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"save_run_events": True})
    (events_path,) = output_dir.rglob("run_events.ndjson")
    events = read_run_events(events_path)
    assert events[0]["kind"] == KIND_DIRECTORY_PROCESS
    assert events[0]["status"] == "started"
    assert isinstance(events[0].get("max_parallel_workers"), int)
    assert isinstance(events[0].get("sheet_workers"), int)
    assert int_value(events[0]["sheet_workers"]) >= 1
    assert int_value(events[0]["max_parallel_workers"]) >= 1
    assert events[-1]["kind"] == KIND_DIRECTORY_PROCESS
    assert events[-1]["status"] == "closed" or events[-1]["status"] == "finished"
    kinds = {str(event["kind"]) for event in events}
    assert "omr.directory.setup" in kinds
    assert "omr.file.read_image" in kinds
    assert "omr.file.preprocessing" in kinds
    assert "omr.file.detection" in kinds
    assert any(kind.startswith("omr.file.detection.") for kind in kinds)
    assert "omr.file.interpretation" in kinds
    # Reduce span carries the real computed thresholds (not UI-invented values).
    thr_finished = [
        event
        for event in events
        if event.get("kind") == KIND_FILE_THRESHOLD_CALCULATION
        and event.get("status") == STATUS_FINISHED
    ]
    assert thr_finished
    for event in thr_finished:
        attrs = cast("dict[str, object]", event.get("attrs") or {})
        assert attrs.get("strategy") == "bubbles_threshold"
        assert isinstance(attrs.get("file_level_fallback_threshold"), (int, float))
        assert float(cast("float", attrs["file_level_fallback_threshold"])) > 0
        assert isinstance(
            attrs.get("outlier_deviation_threshold_for_file"), (int, float)
        )
        assert attrs.get("low_confidence_below") == 0.55
        assert isinstance(attrs.get("sheet_confidence"), (int, float))
        assert 0.0 <= float(cast("float", attrs["sheet_confidence"])) <= 1.0
    det_finished = [
        event
        for event in events
        if str(event.get("kind", "")).startswith("omr.file.detection.bubbles_threshold")
        and event.get("status") == STATUS_FINISHED
        and event.get("field_id")
    ]
    assert det_finished
    confidences = [
        cast("dict[str, object]", event.get("attrs") or {}).get("confidence")
        for event in det_finished
    ]
    assert all(isinstance(value, (int, float)) for value in confidences)
    projected = project_run_events(events)
    processed = cast("dict[str, int]", projected["sheets_processed"])
    assert projected["sheets_planned"] == sum(processed.values())
    assert projected["in_flight"] == 0
    (replay_path,) = output_dir.rglob("replay.html")
    html = replay_path.read_text(encoding="utf-8")
    assert "Hierarchical replay" in html
    assert (
        '"kind":"omr.file.process.routed"' in html or "omr.file.process.routed" in html
    )

    pipeline = open_playback(default_pipeline_plugin(), COARSE_SHEET_TOPOLOGY, events)
    factory = open_playback(default_factory_plugin(), COARSE_SHEET_TOPOLOGY, events)
    pipe_end = pipeline.set_play_time(1_000.0)
    fact_end = factory.set_play_time(1_000.0)
    # Plugins still project sheet destinations from routed events.
    assert pipe_end.aggregates["sheets_processed"] == projected["sheets_processed"]
    assert fact_end.entity_locations == pipe_end.entity_locations


def test_folder_run_writes_no_run_events_by_default(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {})
    assert list(output_dir.rglob("run_events.ndjson")) == []


def test_bind_run_does_not_reset_gauges() -> None:
    telemetry = RunTelemetry(RunMetrics())
    telemetry.run_started(2, run_id="folder")
    span_a = telemetry.mark_sheet_started(sheet_id="a.jpg")
    telemetry.mark_sheet_finished("Results", 0.1, sheet_id="a.jpg", span_id=span_a)
    telemetry.run_closed()
    telemetry.bind_run("request-1")
    span_b = telemetry.mark_sheet_started(sheet_id="upload.jpg")
    telemetry.mark_sheet_finished("Results", 0.2, sheet_id="upload.jpg", span_id=span_b)
    text = telemetry.render_prometheus()
    assert 'omr_sheets_processed_total{destination="Results"} 2\n' in text
    assert "omr_run_sheets_planned 2\n" in text
    assert any(event["run_id"] == "request-1" for event in telemetry.get_events())
