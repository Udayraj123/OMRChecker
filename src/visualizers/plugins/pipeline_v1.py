# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""pipeline.v1: 2D nodes/packets driven by sheet-level (and optional field) events."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core.run_log.event_values import event_seq
from src.core.run_log.events import project_field_wave_progress, project_run_events
from src.core.run_log.kinds import (
    KIND_FILE_LOCATED,
    KIND_FILE_PROCESS,
    KIND_FILE_ROUTED,
    STATUS_STARTED,
)
from src.core.run_log.plant_bays import (
    bay_for_kind,
    is_copy_event,
    located_bay,
    routed_destination,
)
from src.visualizers.contract import (
    PIPELINE_V1_DEFAULTS,
    PIPELINE_V1_SCHEMA,
    PlaybackFrame,
    PluginConfig,
    TimingPolicy,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True)
class CompiledPipeline:
    topology: dict[str, object]
    events: list[dict[str, object]]
    config: PluginConfig
    max_seq: int


class PipelineV1Plugin:
    plugin_id = "pipeline.v1"
    config_schema = PIPELINE_V1_SCHEMA
    defaults = PIPELINE_V1_DEFAULTS

    def build_scene(
        self,
        topology: dict[str, object],
        events: list[dict[str, object]],
        config: PluginConfig | None = None,
    ) -> CompiledPipeline:
        resolved = self.defaults if config is None else config
        max_seq = max((event_seq(event) for event in events), default=0)
        return CompiledPipeline(topology, list(events), resolved, max_seq)

    def render_frame_at(
        self, compiled: CompiledPipeline, play_t: float
    ) -> PlaybackFrame:
        step = compiled.config.timing.step_duration_s
        cursor = int(play_t / step) if step > 0 else compiled.max_seq
        cursor = min(cursor, compiled.max_seq)
        aggregates = project_run_events(compiled.events, cursor)
        field_progress = project_field_wave_progress(compiled.events, cursor)
        locations = project_entity_locations(compiled.events, cursor)
        return PlaybackFrame(
            play_t,
            cursor,
            {**aggregates, "field_waves": field_progress},
            locations,
        )

    def attach_host(self, compiled: CompiledPipeline) -> None:
        """Pure plugin: host owns DOM/canvas attachment."""
        del compiled


def project_entity_locations(
    events: Sequence[Mapping[str, object]],
    cursor: int | None = None,
) -> dict[str, str]:
    """Map sheets and fields onto coarse topology node ids at ``cursor``.

    Prefers ``omr.file.process.located`` (decision 24) when present; falls back
    to kind-prefix bays for older traces. After a sheet has an explicit location
    event (located / routed), kind-prefix bays no longer move that sheet (keeps
    coarse bay hops authoritative over nested field/span kinds).
    """
    locations: dict[str, str] = {}
    explicit_sheets: set[str] = set()
    for event in events:
        seq = event_seq(event)
        if cursor is not None and seq > cursor:
            break
        _apply_location_event(locations, explicit_sheets, event)
    return locations


def _apply_location_event(
    locations: dict[str, str],
    explicit_sheets: set[str],
    event: Mapping[str, object],
) -> None:
    kind = str(event["kind"])
    sheet_id = str(event.get("sheet_id") or "")
    if kind == KIND_FILE_PROCESS and event.get("status") == STATUS_STARTED:
        if sheet_id:
            locations[sheet_id] = "ingress"
        return
    if kind == KIND_FILE_LOCATED:
        _apply_located(locations, explicit_sheets, event, sheet_id)
        return
    if kind == KIND_FILE_ROUTED:
        if sheet_id:
            locations[sheet_id] = routed_destination(event)
            explicit_sheets.add(sheet_id)
        return
    bay = bay_for_kind(kind)
    if bay is None:
        return
    if sheet_id and sheet_id not in explicit_sheets:
        locations[sheet_id] = bay
    field_key = _field_entity_key(event)
    if field_key is not None:
        locations[field_key] = bay


def _apply_located(
    locations: dict[str, str],
    explicit_sheets: set[str],
    event: Mapping[str, object],
    sheet_id: str,
) -> None:
    # Split copies sit on kind bays while the sheet itself stays at the split.
    bay = located_bay(event)
    if is_copy_event(event):
        explicit_sheets.add(sheet_id)
    elif bay and sheet_id:
        locations[sheet_id] = bay
        explicit_sheets.add(sheet_id)


def _field_entity_key(event: Mapping[str, object]) -> str | None:
    field_id = event.get("field_id")
    if not field_id:
        attrs = event.get("attrs")
        if isinstance(attrs, dict):
            field_id = attrs.get("field_id")
    if not field_id:
        return None
    return f"field:{field_id}"


_located_bay = located_bay
_routed_destination = routed_destination
_entity_locations = project_entity_locations


def default_pipeline_plugin() -> PipelineV1Plugin:
    return PipelineV1Plugin()


def aesthetic_timing(step_duration_s: float = 0.2) -> TimingPolicy:
    return TimingPolicy("aesthetic", step_duration_s)
