# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Append-only hierarchical span builder for one sheet or directory segment."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import TYPE_CHECKING

from src.core.run_log.kinds import (
    STATUS_FINISHED,
    STATUS_STARTED,
)
from src.core.run_log.span_ids import assign_unique_span_ids
from src.core.run_log.timestamps import wall_timestamp_iso

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _field_id_entry(field_id: str | None) -> dict[str, object]:
    return {} if field_id is None else {"field_id": field_id}


class EventTrace:
    """Builds nested start/finish events; ``seq`` is filled when merged into telemetry.

    When ``live_sink`` is set (directory runs), every event is published immediately
    in fire order. Telemetry's lock assigns global ``seq``; there is no deferred
    buffer or motion-only flush policy.
    """

    def __init__(
        self,
        *,
        sheet_id: str | None = None,
        live_sink: Callable[[list[dict[str, object]]], None] | None = None,
        enabled: bool = True,
    ) -> None:
        self.sheet_id = sheet_id
        self.enabled = enabled
        self._events: list[dict[str, object]] = []
        self._span_counter = 0
        self._open_span_ids: list[str] = []
        self._live_sink = live_sink if enabled else None

    @classmethod
    def create_for_directory(
        cls,
        sheet_id: str,
        *,
        live_sink: Callable[[list[dict[str, object]]], None] | None = None,
        enabled: bool = True,
    ) -> EventTrace:
        """Sheet trace for a directory run; ``live_sink`` streams every event live."""
        return cls(sheet_id=sheet_id, live_sink=live_sink, enabled=enabled)

    def get_events(self) -> list[dict[str, object]]:
        return [dict(event) for event in self._events]

    def _publish_live(self, event: dict[str, object]) -> None:
        if self._live_sink is not None:
            self._live_sink([dict(event)])

    def _new_span_id(self) -> str:
        span_id = f"tspan-{self._span_counter}"
        self._span_counter += 1
        return span_id

    def _resolve_parent(self, parent_id: str | None) -> str | None:
        if parent_id is not None:
            return parent_id
        if self._open_span_ids:
            return self._open_span_ids[-1]
        return None

    def _append_event(
        self,
        event: dict[str, object],
        *,
        parent_id: str | None = None,
        duration_s: float | None = None,
    ) -> None:
        # Central gate: ``enabled=False`` when outputs.emit/save_run_events are off.
        if not self.enabled:
            return
        resolved_parent = self._resolve_parent(parent_id)
        if resolved_parent is not None:
            event["parent_id"] = resolved_parent
        if duration_s is not None:
            event["duration_s"] = round(duration_s, 6)
        if self.sheet_id is not None:
            event["sheet_id"] = self.sheet_id
        # Emit-time wall clock (UTC ISO). Do not overwrite caller-supplied ``ts``.
        if "ts" not in event:
            event["ts"] = wall_timestamp_iso()
        self._events.append(event)
        self._publish_live(event)

    def start_span(
        self,
        kind: str,
        *,
        parent_id: str | None = None,
        attrs: dict[str, object] | None = None,
        field_id: str | None = None,
    ) -> str:
        span_id = self._new_span_id()
        self._append_event(
            {
                "kind": kind,
                "status": STATUS_STARTED,
                "span_id": span_id,
                "attrs": dict(attrs or {}),
                **_field_id_entry(field_id),
            },
            parent_id=parent_id,
        )
        return span_id

    def finish_span(  # noqa: PLR0913
        self,
        kind: str,
        span_id: str,
        *,
        parent_id: str | None = None,
        duration_s: float | None = None,
        attrs: dict[str, object] | None = None,
        field_id: str | None = None,
    ) -> None:
        self._append_event(
            {
                "kind": kind,
                "status": STATUS_FINISHED,
                "span_id": span_id,
                "attrs": dict(attrs or {}),
                **_field_id_entry(field_id),
            },
            parent_id=parent_id,
            duration_s=duration_s,
        )

    def add_instant_event(
        self,
        kind: str,
        *,
        parent_id: str | None = None,
        duration_s: float | None = None,
        attrs: dict[str, object] | None = None,
        field_id: str | None = None,
    ) -> None:
        """A finished leaf with no separate start (field-level timings / located)."""
        self.finish_span(
            kind,
            self._new_span_id(),
            parent_id=parent_id,
            duration_s=duration_s,
            attrs=attrs,
            field_id=field_id,
        )

    @contextmanager
    def open_span(
        self,
        kind: str,
        *,
        parent_id: str | None = None,
        attrs: dict[str, object] | None = None,
        field_id: str | None = None,
    ) -> Iterator[str]:
        started = perf_counter()
        span_id = self.start_span(
            kind, parent_id=parent_id, attrs=attrs, field_id=field_id
        )
        self._open_span_ids.append(span_id)
        try:
            yield span_id
        finally:
            self._open_span_ids.pop()
            self.finish_span(
                kind,
                span_id,
                parent_id=parent_id,
                duration_s=perf_counter() - started,
                attrs=attrs,
                field_id=field_id,
            )

    def merge_events(self, events: list[dict[str, object]]) -> None:
        if not self.enabled:
            return
        remapped = assign_unique_span_ids(events, next_id=self._new_span_id)
        for event in remapped:
            self._events.append(event)
            self._publish_live(event)


@contextmanager
def optional_span(
    trace: EventTrace | None,
    kind: str,
    *,
    parent_id: str | None = None,
    attrs: dict[str, object] | None = None,
    field_id: str | None = None,
) -> Iterator[str | None]:
    """``open_span`` when a trace is present; otherwise a no-op around the body."""
    if trace is None:
        yield None
        return
    with trace.open_span(
        kind, parent_id=parent_id, attrs=attrs, field_id=field_id
    ) as span_id:
        yield span_id
