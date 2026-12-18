# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Thin façade over ``RunMetrics`` plus an append-only domain event log (L0).

Gauges stay the ops contract. Visualizers and projections consume ``get_events``.
"""

from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from time import perf_counter
from typing import TYPE_CHECKING

from src.core.metrics.registry import RUN_METRICS, RunMetrics
from src.core.run_log.kinds import (
    KIND_DIRECTORY_PROCESS,
    KIND_FILE_LOCATED,
    KIND_FILE_PROCESS,
    KIND_FILE_ROUTED,
    STATUS_FINISHED,
    STATUS_STARTED,
)
from src.core.run_log.span_ids import assign_unique_span_ids
from src.core.run_log.timestamps import wall_timestamp_iso

if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.core.run_log.trace import EventTrace


class RunTelemetry:
    """Updates a metrics registry and records hierarchical domain events."""

    def __init__(self, registry: RunMetrics | None = None) -> None:
        self._registry = RUN_METRICS if registry is None else registry
        self._lock = threading.Lock()
        self._run_id = ""
        self._seq = 0
        self._events: list[dict[str, object]] = []
        self._directory_span_id: str | None = None

    @property
    def registry(self) -> RunMetrics:
        return self._registry

    @property
    def run_id(self) -> str:
        with self._lock:
            return self._run_id

    @property
    def directory_span_id(self) -> str | None:
        return self._directory_span_id

    def bind_run(self, run_id: str) -> None:
        """Set the current ``run_id`` without resetting gauges (HTTP requests)."""
        with self._lock:
            self._run_id = run_id

    def run_started(
        self,
        sheet_count: int,
        *,
        run_id: str | None = None,
        processing: dict[str, object] | None = None,
    ) -> None:
        """Emit ``omr.directory.process`` started with plant concurrency attrs."""
        resolved = uuid.uuid4().hex if run_id is None else run_id
        proc = processing or {}
        configured = max(int(proc.get("max_parallel_workers", 1) or 1), 1)
        effective = proc.get("sheet_workers")
        sheet_workers = (
            max(int(effective), 1)
            if isinstance(effective, (int, float))
            else configured
        )
        field_workers = max(int(proc.get("max_parallel_fields", 1) or 1), 1)
        rendezvous = bool(proc.get("rendezvous_at_detect", False))
        self._registry.reset_run(sheet_count)
        with self._lock:
            self._run_id = resolved
            self._seq = 0
            self._events = []
            self._directory_span_id = None
        self._directory_span_id = self._append_started(
            KIND_DIRECTORY_PROCESS,
            sheets_planned=sheet_count,
            max_parallel_workers=configured,
            sheet_workers=sheet_workers,
            max_parallel_fields=field_workers,
            rendezvous_at_detect=rendezvous,
        )

    def run_closed(self) -> None:
        self._registry.close_run()
        if self._directory_span_id is not None:
            self._append_finished(KIND_DIRECTORY_PROCESS, self._directory_span_id)
            self._directory_span_id = None

    def mark_sheet_started(self, *, sheet_id: str | None = None) -> str:
        """Start ``omr.file.process``; returns its ``span_id``."""
        self._registry.update_sheet_started()
        fields: dict[str, object] = {}
        if sheet_id is not None:
            fields["sheet_id"] = sheet_id
        if self._directory_span_id is not None:
            fields["parent_id"] = self._directory_span_id
        return self._append_started(KIND_FILE_PROCESS, **fields)

    def mark_sheet_finished(  # noqa: PLR0913
        self,
        destination: str,
        seconds: float,
        *,
        sheet_id: str | None = None,
        span_id: str | None = None,
        output_path: str | None = None,
        route_attrs: dict[str, object] | None = None,
    ) -> None:
        self._registry.update_sheet_finished(destination, seconds)
        fields: dict[str, object] = {
            "duration_s": round(seconds, 6),
        }
        if sheet_id is not None:
            fields["sheet_id"] = sheet_id
        if self._directory_span_id is not None:
            fields["parent_id"] = self._directory_span_id
        finished_span = span_id if span_id is not None else f"file-{self._seq + 1}"
        self._append_finished(KIND_FILE_PROCESS, finished_span, **fields)
        parent_id = span_id if span_id is not None else self._directory_span_id
        self._append_event(
            self._routed_event(
                destination,
                finished_span,
                sheet_id,
                parent_id,
                output_path,
                route_attrs,
            )
        )
        self._append_event(
            self._sink_located_event(
                destination,
                finished_span,
                sheet_id,
                parent_id,
                output_path,
                route_attrs,
            )
        )

    def _routed_event(  # noqa: PLR0913
        self,
        destination: str,
        finished_span: str,
        sheet_id: str | None,
        parent_id: str | None,
        output_path: str | None,
        route_attrs: dict[str, object] | None,
    ) -> dict[str, object]:
        attrs: dict[str, object] = {"destination": destination}
        if route_attrs:
            attrs.update(route_attrs)
            attrs["destination"] = destination
        if output_path is not None:
            attrs["output_path"] = output_path
        # destination / output_path live in attrs only (no top-level dual-write).
        event: dict[str, object] = {
            "kind": KIND_FILE_ROUTED,
            "status": STATUS_FINISHED,
            "span_id": f"route-{finished_span}",
            "attrs": attrs,
        }
        if sheet_id is not None:
            event["sheet_id"] = sheet_id
        if parent_id is not None:
            event["parent_id"] = parent_id
        return event

    def _sink_located_event(  # noqa: PLR0913
        self,
        destination: str,
        finished_span: str,
        sheet_id: str | None,
        parent_id: str | None,
        output_path: str | None,
        route_attrs: dict[str, object] | None,
    ) -> dict[str, object]:
        attrs: dict[str, object] = {"bay": destination}
        if route_attrs:
            # Sink located keeps bay + diagnostic crumbs (not full route mirror).
            for key in (
                "route_reason",
                "diagnosis_code",
                "diagnosis_stage",
                "error_code",
                "is_multi_marked",
                "is_identifier_multi_marked",
            ):
                if key in route_attrs:
                    attrs[key] = route_attrs[key]
        if output_path is not None:
            attrs["output_path"] = output_path
        event: dict[str, object] = {
            "kind": KIND_FILE_LOCATED,
            "status": STATUS_FINISHED,
            "span_id": f"located-{finished_span}-{destination}",
            "attrs": attrs,
        }
        if sheet_id is not None:
            event["sheet_id"] = sheet_id
        if parent_id is not None:
            event["parent_id"] = parent_id
        return event

    def append_trace(self, trace: EventTrace) -> None:
        self.append_events(trace.get_events())

    def get_snapshot(self) -> dict[str, object]:
        return self._registry.get_snapshot()

    def get_events(self) -> list[dict[str, object]]:
        with self._lock:
            return [dict(event) for event in self._events]

    def append_events(
        self,
        events: list[dict[str, object]],
        *,
        span_id_map: dict[str, str] | None = None,
    ) -> None:
        """Append events with unique span ids. Reuse ``span_id_map`` for chunked flushes."""
        span_counter = 0

        def next_span_id() -> str:
            nonlocal span_counter
            with self._lock:
                span_counter += 1
                return f"span-{self._seq + span_counter}"

        remapped = assign_unique_span_ids(
            events, next_id=next_span_id, span_id_map=span_id_map
        )
        for fields in remapped:
            payload = {key: value for key, value in fields.items() if key != "seq"}
            self._append_event(payload)

    def render_prometheus(self) -> str:
        return self._registry.render_prometheus()

    @contextmanager
    def open_span(
        self,
        kind: str,
        *,
        parent_id: str | None = None,
        attrs: dict[str, object] | None = None,
        **fields: object,
    ) -> Iterator[str]:
        started = perf_counter()
        span_id = self._append_started(kind, parent_id=parent_id, attrs=attrs, **fields)
        try:
            yield span_id
        finally:
            self._append_finished(
                kind,
                span_id,
                parent_id=parent_id,
                duration_s=perf_counter() - started,
                attrs=attrs,
                **fields,
            )

    def _append_started(self, kind: str, **fields: object) -> str:
        with self._lock:
            self._seq += 1
            span_id = str(fields.pop("span_id", f"span-{self._seq}"))
            attrs = fields.pop("attrs", None)
            parent_id = fields.pop("parent_id", None)
            event: dict[str, object] = {
                "seq": self._seq,
                "run_id": self._run_id,
                "kind": kind,
                "status": STATUS_STARTED,
                "span_id": span_id,
                "attrs": dict(attrs) if isinstance(attrs, dict) else {},
                **fields,
            }
            if parent_id is not None:
                event["parent_id"] = parent_id
            if "ts" not in event:
                event["ts"] = wall_timestamp_iso()
            self._events.append(event)
            return span_id

    def _append_finished(self, kind: str, span_id: str, **fields: object) -> None:
        attrs = fields.pop("attrs", None)
        parent_id = fields.pop("parent_id", None)
        payload: dict[str, object] = {
            "kind": kind,
            "status": STATUS_FINISHED,
            "span_id": span_id,
            "attrs": dict(attrs) if isinstance(attrs, dict) else {},
            **fields,
        }
        if parent_id is not None:
            payload["parent_id"] = parent_id
        self._append_event(payload)

    def _append_event(self, fields: dict[str, object]) -> None:
        with self._lock:
            self._seq += 1
            event = {
                "seq": self._seq,
                "run_id": self._run_id,
                "attrs": {},
                **fields,
            }
            if "ts" not in event:
                event["ts"] = wall_timestamp_iso()
            self._events.append(event)


DEFAULT_TELEMETRY = RunTelemetry()
