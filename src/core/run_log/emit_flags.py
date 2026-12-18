# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Central gate for hierarchical run-log / factory event emission."""

from __future__ import annotations

from typing import Protocol


class _OutputsFlags(Protocol):
    emit_run_events: bool
    save_run_events: bool


def should_emit_run_events(outputs: _OutputsFlags | None) -> bool:
    """True when call sites should record ``EventTrace`` / factory NDJSON events.

    ``outputs.emit_run_events`` is the explicit collection switch. ``save_run_events``
    implies collection so existing export configs keep working with a single flag.
    Gauges / Prometheus (``metrics_port``, field-op summary flags) stay independent.
    """
    if outputs is None:
        return False
    if bool(getattr(outputs, "emit_run_events", False)):
        return True
    return bool(getattr(outputs, "save_run_events", False))
