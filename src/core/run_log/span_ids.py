# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Assign globally unique span ids when merging local sheet traces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.run_log.kinds import STATUS_FINISHED, STATUS_STARTED

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def assign_unique_span_ids(
    events: Sequence[Mapping[str, object]],
    *,
    next_id: Callable[[], str],
    span_id_map: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    """Copy events with unique ``span_id`` values (local ids restart per trace).

    Each sheet ``EventTrace`` reuses ids like ``tspan-0``. Merging sheets (or
    flushing one sheet in chunks) would collide without remapping. ``started``
    opens a local→unique entry; ``finished`` closes it; finished-only leaves
    allocate immediately. Parents that are not local ids (external anchors)
    are left unchanged.

    Reuse the same ``span_id_map`` across chunked flushes so start/finish pairs
    stay stable under live streaming.
    """
    local_to_unique = {} if span_id_map is None else span_id_map
    remapped: list[dict[str, object]] = []
    for raw in events:
        event = dict(raw)
        local_span = raw.get("span_id")
        status = raw.get("status")
        if isinstance(local_span, str):
            if status == STATUS_STARTED:
                unique = next_id()
                local_to_unique[local_span] = unique
                event["span_id"] = unique
            elif status == STATUS_FINISHED and local_span in local_to_unique:
                event["span_id"] = local_to_unique[local_span]
            else:
                event["span_id"] = next_id()
        parent = raw.get("parent_id")
        if isinstance(parent, str) and parent in local_to_unique:
            event["parent_id"] = local_to_unique[parent]
        if (
            isinstance(local_span, str)
            and status == STATUS_FINISHED
            and local_to_unique.get(local_span) == event.get("span_id")
        ):
            local_to_unique.pop(local_span, None)
        remapped.append(event)
    return remapped
