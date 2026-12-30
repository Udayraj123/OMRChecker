# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""factory3d.v1: conveyor / junction / chute view over the same L0 events.

Motion prefers ``omr.file.process.located`` bay ids including ``pp.*``
preprocessor junctions (decision 24); falls back to kind-prefix bays. Duration
soft-clips drive belt / bay / dwell intensity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from src.core.run_log.event_values import event_seq, float_value
from src.core.run_log.events import (
    project_field_op_counts,
    project_field_op_duration_histogram,
    project_run_events,
)
from src.core.run_log.kinds import (
    KIND_FILE_PROCESS,
    KIND_FILE_ROUTED,
    KIND_FILE_THRESHOLD_CALCULATION,
    STATUS_FINISHED,
)
from src.visualizers.bay_activity import project_bay_activity
from src.visualizers.contract import (
    PlaybackFrame,
    PluginConfig,
    TimingPolicy,
)
from src.visualizers.duration_map import (
    belt_speed_scale,
    duration_to_intensity,
    dwell_seconds_from_duration,
)
from src.visualizers.plugins.pipeline_v1 import project_entity_locations

FACTORY3D_V1_DEFAULTS = PluginConfig(
    TimingPolicy("hybrid", 0.3),
    {"belt_speed": 1.0, "show_chutes": True},
)

FACTORY3D_V1_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "timing": {"type": "object"},
        "params": {
            "type": "object",
            "properties": {
                "belt_speed": {"type": "number"},
                "show_chutes": {"type": "boolean"},
            },
        },
    },
}


@dataclass(frozen=True)
class CompiledFactory:
    topology: dict[str, object]
    events: list[dict[str, object]]
    config: PluginConfig
    max_seq: int


class Factory3dV1Plugin:
    plugin_id = "factory3d.v1"
    config_schema: ClassVar[dict[str, object]] = FACTORY3D_V1_SCHEMA
    defaults = FACTORY3D_V1_DEFAULTS

    def build_scene(
        self,
        topology: dict[str, object],
        events: list[dict[str, object]],
        config: PluginConfig | None = None,
    ) -> CompiledFactory:
        resolved_config = self.defaults if config is None else config
        max_seq = max((event_seq(event) for event in events), default=0)
        return CompiledFactory(topology, list(events), resolved_config, max_seq)

    def render_frame_at(
        self, compiled: CompiledFactory, play_t: float
    ) -> PlaybackFrame:
        step_duration_s = compiled.config.timing.step_duration_s
        cursor = (
            int(play_t / step_duration_s) if step_duration_s > 0 else compiled.max_seq
        )
        cursor = min(cursor, compiled.max_seq)
        aggregates = project_run_events(compiled.events, cursor)
        aggregates["factory"] = project_factory_frame(compiled.events, cursor)
        return PlaybackFrame(
            play_t,
            cursor,
            aggregates,
            project_entity_locations(compiled.events, cursor),
        )

    def attach_host(self, compiled: CompiledFactory) -> None:
        """Pure plugin: host owns Three.js / canvas attachment."""
        del compiled

    def on_select(
        self, compiled: CompiledFactory, play_t: float, entity_id: str
    ) -> dict[str, object]:
        """Zoom faceplate from L2 at the current cursor (duration + path detail)."""
        frame = self.render_frame_at(compiled, play_t)
        location = frame.entity_locations.get(entity_id)
        faceplate = project_entity_faceplate(
            compiled.events, frame.cursor_seq, entity_id, location
        )
        return {
            "entity_id": entity_id,
            "location": location,
            "cursor_seq": frame.cursor_seq,
            "aggregates": frame.aggregates,
            **faceplate,
        }


def project_factory_frame(
    events: list[dict[str, object]], cursor: int
) -> dict[str, object]:
    """Bay load, chute flash, and duration-driven intensity at ``cursor``."""
    field_counts = project_field_op_counts(events, cursor)
    recent_duration = _recent_mean_duration(events, cursor)
    intensity = duration_to_intensity(recent_duration)
    # Match bayLoad in factory3d-app projectL0.ts: collector aliases share the
    # interpret + produce + reduce sum; evaluate counts finished score/output.
    collector_load = (
        field_counts.get("interpret", 0)
        + field_counts.get("produce", 0)
        + field_counts.get("reduce", 0)
    )
    bay_load = {
        "detect": field_counts.get("detect", 0),
        "collector": collector_load,
        "fields": collector_load,
        "answers": collector_load,
        "interpret": collector_load,
        "evaluate": _evaluate_finished_count(events, cursor),
    }
    chute_flash = _latest_routed_destination(events, cursor)
    return {
        "intensity": round(intensity, 4),
        "recent_duration_s": round(recent_duration, 6),
        "belt_speed_scale": round(belt_speed_scale(recent_duration), 4),
        "dwell_s": round(dwell_seconds_from_duration(recent_duration), 4),
        "bay_load": bay_load,
        "field_op_counts": field_counts,
        "chute_flash": chute_flash,
        # Strategy layers for detect / evaluate side panels (host paints only).
        "bay_activity": project_bay_activity(events, cursor),
    }


def _evaluate_finished_count(events: list[dict[str, object]], cursor: int) -> int:
    """Count finished evaluation events up to ``cursor``."""
    count = 0
    for event in events:
        if event_seq(event) > cursor:
            break
        if event.get("status") != STATUS_FINISHED:
            continue
        kind = str(event.get("kind") or "")
        if kind.startswith("omr.file.evaluation"):
            count += 1
    return count


def project_entity_faceplate(
    events: list[dict[str, object]],
    cursor: int,
    entity_id: str,
    location: str | None,
) -> dict[str, object]:
    """Rich faceplate payload: path, histogram, top slow fields for one entity."""
    output_path = _output_path_for_entity(events, cursor, entity_id)
    destination = _destination_for_entity(events, cursor, entity_id) or location
    histogram = project_field_op_duration_histogram(events, cursor)
    slow_fields = _top_slow_fields(events, cursor, entity_id, limit=8)
    sheet_duration = _sheet_duration(events, cursor, entity_id)
    confidence = _sheet_confidence_summary(events, cursor, entity_id)
    return {
        "destination": destination,
        "output_path": output_path,
        "sheet_duration_s": sheet_duration,
        "duration_histogram": histogram,
        "top_slow_fields": slow_fields,
        "confidence": confidence,
    }


def _recent_mean_duration(
    events: list[dict[str, object]], cursor: int, lookback: int = 12
) -> float:
    durations: list[float] = []
    for event in reversed(events):
        seq = event_seq(event)
        if seq > cursor:
            continue
        if event.get("status") != STATUS_FINISHED:
            continue
        duration = event.get("duration_s")
        if isinstance(duration, (int, float)) and float(duration) > 0:
            durations.append(float(duration))
        if len(durations) >= lookback:
            break
    if not durations:
        return 0.0
    return sum(durations) / len(durations)


def _latest_routed_destination(
    events: list[dict[str, object]], cursor: int
) -> str | None:
    for event in reversed(events):
        if event_seq(event) > cursor:
            continue
        if event.get("kind") != KIND_FILE_ROUTED:
            continue
        destination = event.get("destination")
        if destination:
            return str(destination)
        attrs = event.get("attrs")
        if isinstance(attrs, dict) and attrs.get("destination"):
            return str(attrs["destination"])
        return "Results"
    return None


def _output_path_for_entity(
    events: list[dict[str, object]], cursor: int, entity_id: str
) -> str | None:
    for event in reversed(events):
        if event_seq(event) > cursor:
            continue
        if event.get("kind") != KIND_FILE_ROUTED:
            continue
        if str(event.get("sheet_id") or "") != entity_id:
            continue
        path = event.get("output_path")
        if path:
            return str(path)
        attrs = event.get("attrs")
        if isinstance(attrs, dict) and attrs.get("output_path"):
            return str(attrs["output_path"])
        return None
    return None


def _destination_for_entity(
    events: list[dict[str, object]], cursor: int, entity_id: str
) -> str | None:
    for event in reversed(events):
        if event_seq(event) > cursor:
            continue
        if event.get("kind") != KIND_FILE_ROUTED:
            continue
        if str(event.get("sheet_id") or "") != entity_id:
            continue
        destination = event.get("destination")
        if destination:
            return str(destination)
        attrs = event.get("attrs")
        if isinstance(attrs, dict) and attrs.get("destination"):
            return str(attrs["destination"])
        return "Results"
    return None


def _sheet_duration(
    events: list[dict[str, object]], cursor: int, entity_id: str
) -> float | None:
    for event in reversed(events):
        if event_seq(event) > cursor:
            continue
        if event.get("kind") != KIND_FILE_PROCESS:
            continue
        if event.get("status") != STATUS_FINISHED:
            continue
        if str(event.get("sheet_id") or "") != entity_id:
            continue
        duration = event.get("duration_s")
        if isinstance(duration, (int, float)):
            return round(float(duration), 6)
        return None
    return None


def _float_attr(attrs: dict[str, object], key: str) -> float | None:
    raw = attrs.get(key)
    return float(raw) if isinstance(raw, (int, float)) else None


def _sheet_confidence_summary(  # noqa: C901
    events: list[dict[str, object]], cursor: int, entity_id: str
) -> dict[str, object]:
    """Field mean confidence + sheet_confidence from reduce attrs for one sheet."""
    field_confidences: list[float] = []
    sheet_confidence: float | None = None
    low_confidence_below: float | None = None
    for event in events:
        if event_seq(event) > cursor:
            break
        if str(event.get("sheet_id") or "") != entity_id:
            continue
        if event.get("status") != STATUS_FINISHED:
            continue
        attrs = event.get("attrs")
        if not isinstance(attrs, dict):
            continue
        kind = str(event.get("kind") or "")
        if kind.startswith("omr.file.detection.bubbles_threshold"):
            field_confidence = _float_attr(attrs, "confidence")
            if field_confidence is not None:
                field_confidences.append(field_confidence)
        elif kind == KIND_FILE_THRESHOLD_CALCULATION:
            raw_sheet_confidence = _float_attr(attrs, "sheet_confidence")
            if raw_sheet_confidence is not None:
                sheet_confidence = raw_sheet_confidence
            raw_low_below = _float_attr(attrs, "low_confidence_below")
            if raw_low_below is not None:
                low_confidence_below = raw_low_below
    mean_field_confidence = (
        round(sum(field_confidences) / len(field_confidences), 4)
        if field_confidences
        else None
    )
    return {
        "field_count": len(field_confidences),
        "mean_field_confidence": mean_field_confidence,
        "sheet_confidence": sheet_confidence,
        "low_confidence_below": low_confidence_below,
    }


def _top_slow_fields(
    events: list[dict[str, object]],
    cursor: int,
    entity_id: str,
    *,
    limit: int,
) -> list[dict[str, object]]:
    field_timings: list[dict[str, object]] = []
    for event in events:
        if event_seq(event) > cursor:
            break
        if event.get("status") != STATUS_FINISHED:
            continue
        event_sheet_id = str(event.get("sheet_id") or "")
        if entity_id.startswith("field:"):
            field_id = entity_id.removeprefix("field:")
            event_attrs = event.get("attrs")
            event_field = event.get("field_id") or (
                event_attrs.get("field_id") if isinstance(event_attrs, dict) else None
            )
            if str(event_field or "") != field_id:
                continue
        elif event_sheet_id and event_sheet_id != entity_id:
            continue
        field_id = event.get("field_id")
        attrs = event.get("attrs")
        if not field_id and isinstance(attrs, dict):
            field_id = attrs.get("field_id")
        if not field_id:
            continue
        duration = event.get("duration_s")
        if not isinstance(duration, (int, float)):
            continue
        field_timings.append(
            {
                "field_id": str(field_id),
                "kind": str(event.get("kind")),
                "duration_s": round(float(duration), 6),
            }
        )
    field_timings.sort(
        key=lambda timing: float_value(timing["duration_s"]), reverse=True
    )
    return field_timings[:limit]


def default_factory_plugin() -> Factory3dV1Plugin:
    return Factory3dV1Plugin()
