# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Central gate for hierarchical run-log / factory event emission."""

from __future__ import annotations


def should_emit_run_events(outputs: object | None) -> bool:
    """True when call sites should record ``EventTrace`` / factory NDJSON events.

    ``outputs.emit_run_events`` is the explicit collection switch. ``save_run_events``
    and the field-op summary flags (``emit_field_op_counts``,
    ``emit_field_duration_histogram``, ``emit_confusion_counts``) imply collection, since they are projections of
    the collected events. Gauges / Prometheus (``metrics_port``) stay independent.
    """
    if outputs is None:
        return False
    return any(
        bool(getattr(outputs, flag, False))
        for flag in (
            "emit_run_events",
            "save_run_events",
            "emit_field_op_counts",
            "emit_field_duration_histogram",
            "emit_confusion_counts",
        )
    )
