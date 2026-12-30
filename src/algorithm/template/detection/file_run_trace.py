# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Run-event emitters for one file's detection and interpretation passes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.algorithm.template.detection.schedule.pass_plan import (
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_PRODUCE,
    pass_plan_for,
)
from src.algorithm.template.detection.signals import (
    detection_signal_attrs,
    interpretation_signal_attrs,
)
from src.core.run_log.kinds import (
    KIND_FILE_DETECTION,
    KIND_FILE_LOCATED,
    detection_kind,
    interpretation_kind,
)
from src.core.run_log.plant_bays import (
    COPY_ADVANCE_JUNCTION,
    NEXT_TRACK_AFTER,
    SPLIT_COPY_JUNCTION,
    SPLIT_ENTRY_TRACK_IDS,
    track_for_kind,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from src.algorithm.template.detection.template_file_runner import (
        TemplateFileRunner,
    )
    from src.core.run_log.trace import EventTrace


def kind_has_phase(field_detection_type: str, phase: str) -> bool:
    return any(
        wave.phase == phase for wave in pass_plan_for(field_detection_type).waves
    )


def emit_split_copies(trace: EventTrace, field_detection_types: Iterable[str]) -> None:
    """Send one copy of the sheet to each kind bay the template uses."""
    tracks = {
        track_for_kind(detection_kind(field_type))
        for field_type in field_detection_types
    }
    for track in SPLIT_ENTRY_TRACK_IDS:
        if track in tracks:
            trace.add_instant_event(
                KIND_FILE_LOCATED,
                attrs={"bay": track, "junction": SPLIT_COPY_JUNCTION},
            )


def emit_copy_advances(trace: EventTrace, field_detection_types: Iterable[str]) -> None:
    """Move each sheet copy that has a follow-up bay on to it."""
    tracks = {
        track_for_kind(detection_kind(field_type))
        for field_type in field_detection_types
    }
    for track, next_track in NEXT_TRACK_AFTER.items():
        if track in tracks:
            trace.add_instant_event(
                KIND_FILE_LOCATED,
                attrs={
                    "bay": next_track,
                    "from_bay": track,
                    "junction": COPY_ADVANCE_JUNCTION,
                },
            )


def trace_detection_wave(
    trace: EventTrace,
    detections: list[tuple[Any, Any, float]],
) -> None:
    """Emit detect-phase field points; produce-wave readers attach signals on interpret."""
    with trace.open_span(KIND_FILE_DETECTION) as detection_span:
        kind_spans: dict[str, str] = {}
        for field, detection, duration_s in detections:
            if not kind_has_phase(field.field_detection_type, PHASE_DETECT):
                continue
            type_kind = detection_kind(field.field_detection_type)
            if type_kind not in kind_spans:
                kind_spans[type_kind] = trace.start_span(
                    type_kind, parent_id=detection_span
                )
            attrs: dict[str, object] = {"phase": PHASE_DETECT, "pass_index": 0}
            attrs.update(detection_signal_attrs(field.field_detection_type, detection))
            trace.add_instant_event(
                type_kind,
                parent_id=kind_spans[type_kind],
                duration_s=duration_s,
                field_id=field.field_label,
                attrs=attrs,
            )
        for type_kind, span_id in kind_spans.items():
            trace.finish_span(type_kind, span_id, parent_id=detection_span)


def interpretations_by_field_label(
    template_file_runner: TemplateFileRunner,
) -> dict[str, Any]:
    by_label: dict[str, Any] = {}
    runners = getattr(template_file_runner, "field_detection_type_file_runners", {})
    for runner in runners.values():
        aggregates = runner.get_file_level_interpretation_aggregates()
        if not isinstance(aggregates, dict):
            continue
        stored = aggregates.get("field_id_to_interpretation") or {}
        if not isinstance(stored, dict):
            continue
        for interpretation in stored.values():
            field = getattr(interpretation, "field", None)
            label = getattr(field, "field_label", None)
            if label is not None:
                by_label[str(label)] = interpretation
    return by_label


def trace_interpretation_fields(
    trace: EventTrace,
    fields: list[Any],
    ctx: dict[str, Any],
) -> None:
    parent = str(ctx["parent"])
    kind_spans: dict[str, str] = ctx["kind_spans"]
    timings: list[tuple[Any, float]] = ctx["timings"]
    raw_answers = ctx.get("answers") or {}
    values: dict[str, Any] = raw_answers if isinstance(raw_answers, dict) else {}
    detections_by_label = ctx.get("detections_by_label") or {}
    interpretations_by_label = ctx.get("interpretations_by_label") or {}
    timing_by_label = {field.field_label: duration_s for field, duration_s in timings}
    for field in fields:
        if kind_has_phase(field.field_detection_type, PHASE_INTERPRET):
            phase, pass_index = PHASE_INTERPRET, 2
        elif kind_has_phase(field.field_detection_type, PHASE_PRODUCE):
            phase, pass_index = PHASE_PRODUCE, 0
        else:
            continue
        type_kind = interpretation_kind(field.field_detection_type)
        if type_kind not in kind_spans:
            kind_spans[type_kind] = trace.start_span(type_kind, parent_id=parent)
        attrs: dict[str, object] = {"phase": phase, "pass_index": pass_index}
        if field.field_label in values:
            attrs["value"] = values[field.field_label]
        detection = detections_by_label.get(field.field_label)
        if detection is not None:
            attrs.update(detection_signal_attrs(field.field_detection_type, detection))
        interpretation = interpretations_by_label.get(field.field_label)
        if interpretation is not None:
            attrs.update(
                interpretation_signal_attrs(field.field_detection_type, interpretation)
            )
        trace.add_instant_event(
            type_kind,
            parent_id=kind_spans[type_kind],
            duration_s=timing_by_label.get(field.field_label, 0.0),
            field_id=field.field_label,
            attrs=attrs,
        )
