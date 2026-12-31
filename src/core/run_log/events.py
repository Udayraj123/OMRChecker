# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Sheet/run domain events (L0) and pure projections (L2)."""

from __future__ import annotations

import gzip
import json
from bisect import bisect_left
from typing import TYPE_CHECKING, Final, cast

from src.core.metrics.registry import DESTINATIONS
from src.core.run_log.event_values import event_seq, float_value, int_value
from src.core.run_log.kinds import (
    KIND_DIRECTORY_PROCESS,
    KIND_FILE_DETECTION,
    KIND_FILE_INTERPRETATION,
    KIND_FILE_PROCESS,
    KIND_FILE_ROUTED,
    KIND_FILE_THRESHOLD_CALCULATION,
    STATUS_FINISHED,
    STATUS_STARTED,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

# Re-export legacy names used by older tests/call sites during migration.
KIND_RUN_TRANSITION: Final = KIND_DIRECTORY_PROCESS
KIND_SHEET_TRANSITION: Final = KIND_FILE_PROCESS
KIND_SHEET_ROUTED: Final = KIND_FILE_ROUTED


def project_run_events(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
) -> dict[str, object]:
    """Reduce events with ``seq <= cursor`` (or all) to a ``get_snapshot``-shaped dict."""
    sheets_planned = 0
    max_parallel_workers = 1
    sheet_workers = 1
    max_parallel_fields = 1
    rendezvous_at_detect = False
    processed: dict[str, int] = dict.fromkeys(DESTINATIONS, 0)
    in_flight = 0
    duration_sum = 0.0
    duration_count = 0
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        kind = str(event["kind"])
        status = event.get("status")
        if kind == KIND_DIRECTORY_PROCESS and status == STATUS_STARTED:
            sheets_planned = int_value(event.get("sheets_planned"))
            max_parallel_workers = int_value(event.get("max_parallel_workers"), 1) or 1
            sheet_workers = (
                int_value(event.get("sheet_workers"), max_parallel_workers) or 1
            )
            max_parallel_fields = int_value(event.get("max_parallel_fields"), 1) or 1
            rendezvous_at_detect = bool(event.get("rendezvous_at_detect", False))
        elif kind == KIND_FILE_PROCESS:
            in_flight, duration_sum, duration_count = _apply_file_process(
                status, event, in_flight, duration_sum, duration_count
            )
        elif kind == KIND_FILE_ROUTED:
            destination = _routed_destination(event)
            if destination:
                processed[destination] = processed.get(destination, 0) + 1
    return {
        "sheets_planned": sheets_planned,
        "max_parallel_workers": max_parallel_workers,
        "sheet_workers": sheet_workers,
        "max_parallel_fields": max_parallel_fields,
        "rendezvous_at_detect": rendezvous_at_detect,
        "sheets_processed": processed,
        "in_flight": in_flight,
        "duration_seconds": {
            "sum": round(duration_sum, 6),
            "count": duration_count,
        },
    }


def _apply_file_process(
    status: object,
    event: Mapping[str, object],
    in_flight: int,
    duration_sum: float,
    duration_count: int,
) -> tuple[int, float, int]:
    if status == STATUS_STARTED:
        return in_flight + 1, duration_sum, duration_count
    if status == STATUS_FINISHED:
        duration = event.get("duration_s")
        if isinstance(duration, (int, float)):
            duration_sum += float(duration)
            duration_count += 1
        return max(in_flight - 1, 0), duration_sum, duration_count
    return in_flight, duration_sum, duration_count


def _routed_destination(event: Mapping[str, object]) -> str:
    destination = str(event.get("destination", ""))
    if destination:
        return destination
    attrs = event.get("attrs")
    if isinstance(attrs, dict):
        return str(cast("dict[str, object]", attrs).get("destination", ""))
    return ""


def _field_id(event: Mapping[str, object]) -> str:
    if "field_id" in event:
        return str(event["field_id"])
    attrs = event.get("attrs")
    if isinstance(attrs, dict) and "field_id" in attrs:
        return str(attrs["field_id"])
    return ""


def _phase_for_event(event: Mapping[str, object]) -> str | None:
    """Map hierarchical kinds onto detect/reduce/interpret/produce buckets."""
    if event.get("status") == STATUS_STARTED:
        return None
    kind = str(event["kind"])
    if kind.startswith(f"{KIND_FILE_DETECTION}.") and _field_id(event):
        return "detect"
    if kind == KIND_FILE_THRESHOLD_CALCULATION:
        return "reduce"
    if (
        kind.startswith(f"{KIND_FILE_INTERPRETATION}.")
        and kind != KIND_FILE_THRESHOLD_CALCULATION
        and _field_id(event)
    ):
        attrs = event.get("attrs")
        if isinstance(attrs, dict) and attrs.get("phase") == "produce":
            return "produce"
        return "interpret"
    return None


def project_field_wave_progress(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
) -> dict[str, object]:
    """HUD projection: fields finished per phase and whether file reduce ran."""
    detect_done: list[str] = []
    interpret_done: list[str] = []
    reduce_finished = False
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        phase = _phase_for_event(event)
        if phase == "detect":
            detect_done.append(_field_id(event))
        elif phase == "interpret":
            interpret_done.append(_field_id(event))
        elif phase == "reduce":
            reduce_finished = True
    return {
        "detect_done": detect_done,
        "interpret_done": interpret_done,
        "reduce_finished": reduce_finished,
        "waves_complete": reduce_finished
        and len(detect_done) > 0
        and len(interpret_done) == len(detect_done),
    }


def project_field_op_counts(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
) -> dict[str, int]:
    """Count field/reduce ops by phase."""
    counts: dict[str, int] = {
        "detect": 0,
        "reduce": 0,
        "interpret": 0,
        "produce": 0,
        "analytics": 0,
    }
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        phase = _phase_for_event(event)
        if phase in counts:
            counts[phase] += 1
    return counts


FIELD_DURATION_BUCKETS: Final[tuple[float, ...]] = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
)
FIELD_DURATION_BUCKET_LABELS: Final[tuple[str, ...]] = (
    "0.001",
    "0.005",
    "0.01",
    "0.025",
    "0.05",
    "0.1",
    "0.25",
    "0.5",
    "1",
)


def project_field_op_duration_histogram(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
) -> dict[str, dict[str, object]]:
    """Per-phase duration histograms from finished field/reduce leaves."""
    phases = ("detect", "reduce", "interpret", "produce", "analytics")
    labels = [*FIELD_DURATION_BUCKET_LABELS, "+Inf"]
    histograms: dict[str, dict[str, object]] = {
        phase: {
            "buckets": dict.fromkeys(labels, 0),
            "sum": 0.0,
            "count": 0,
        }
        for phase in phases
    }
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        phase = _phase_for_event(event)
        if phase is None:
            continue
        phase_hist = histograms.get(phase)
        if phase_hist is None:
            continue
        duration = event.get("duration_s")
        if not isinstance(duration, (int, float)):
            continue
        seconds = float(duration)
        label = labels[bisect_left(FIELD_DURATION_BUCKETS, seconds)]
        buckets = cast("dict[str, int]", phase_hist["buckets"])
        buckets[label] += 1
        phase_hist["sum"] = round(float_value(phase_hist["sum"]) + seconds, 6)
        phase_hist["count"] = int_value(phase_hist["count"]) + 1
    return histograms


def project_hierarchy(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
    *,
    parent_id: str | None = None,
) -> list[dict[str, object]]:
    """Tree of spans visible at ``parent_id`` (``None`` = top-level) up to ``cursor``."""
    by_span: dict[str, dict[str, object]] = {}
    children: dict[str | None, list[str]] = {}
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        span_id = event.get("span_id")
        if not isinstance(span_id, str):
            continue
        event_parent = event.get("parent_id")
        parent_key: str | None = str(event_parent) if event_parent is not None else None
        node = by_span.setdefault(
            span_id,
            {
                "span_id": span_id,
                "kind": str(event["kind"]),
                "parent_id": parent_key,
                "status": str(event.get("status", "")),
                "duration_s": None,
                "sheet_id": event.get("sheet_id"),
                "field_id": _field_id(event) or None,
                "child_count": 0,
                "has_children": False,
            },
        )
        node["status"] = str(event.get("status", node["status"]))
        node["kind"] = str(event["kind"])
        if event.get("duration_s") is not None:
            node["duration_s"] = event.get("duration_s")
        if parent_key not in children:
            children[parent_key] = []
        if span_id not in children[parent_key]:
            children[parent_key].append(span_id)

    for span_id, kids in children.items():
        if span_id is None:
            continue
        if span_id in by_span:
            by_span[span_id]["child_count"] = len(kids)
            by_span[span_id]["has_children"] = len(kids) > 0

    ordered_ids = children.get(parent_id, [])
    return [by_span[span_id] for span_id in ordered_ids if span_id in by_span]


def write_run_events(output_dir: Path, events: Sequence[Mapping[str, object]]) -> Path:
    """Append-only NDJSON next to the CSVs (one object per line)."""
    path = output_dir / "run_events.ndjson"
    path.write_text(
        "".join(
            json.dumps(dict(event), separators=(",", ":"), sort_keys=True) + "\n"
            for event in events
        ),
        encoding="utf-8",
    )
    return path


def read_run_events(path: Path) -> list[dict[str, object]]:
    """Load ``run_events.ndjson``, plain or ``.gz`` (one JSON object per non-empty line)."""
    events: list[dict[str, object]] = []
    content = path.read_bytes()
    if path.suffix == ".gz":
        content = gzip.decompress(content)
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        loaded = json.loads(line)
        if not isinstance(loaded, dict):
            msg = f"run event must be a JSON object, got {type(loaded).__name__}"
            raise TypeError(msg)
        events.append(dict(loaded))
    return events
