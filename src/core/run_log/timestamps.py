# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Wall-clock stamps for run_events (factory3d scrub clock)."""

from __future__ import annotations

from datetime import UTC, datetime


def wall_timestamp_iso() -> str:
    """UTC ISO-8601 with millisecond precision (``…Z``).

    Challenges (see ``docs/v2/factory3d/detect-confidence.md``): under parallel
    sheets, ``seq`` order (telemetry lock) can disagree with wall ``ts`` order;
    clock skew / NTP steps affect absolute times; this is emit time, not
    work-start time for long spans.
    """
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
