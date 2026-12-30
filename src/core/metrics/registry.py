# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Run progress metrics, rendered as Prometheus text (version 0.0.4).

One process-wide registry: the CLI folder loop and the HTTP server both record into it.
Metric names, label values and bucket bounds are shared with ``ts/src/app/run_metrics.ts``;
the golden text in both test suites must match.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from typing import Final

DESTINATIONS: Final[tuple[str, ...]] = ("Results", "MultiMarked", "Errors")
# Upper bounds in seconds. The labels are literal strings so both languages print them alike.
DURATION_BUCKETS: Final[tuple[float, ...]] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
BUCKET_LABELS: Final[tuple[str, ...]] = (
    "0.05",
    "0.1",
    "0.25",
    "0.5",
    "1",
    "2.5",
    "5",
    "10",
)
CONTENT_TYPE: Final[str] = "text/plain; version=0.0.4; charset=utf-8"


class RunMetrics:
    """Counters and gauges for sheets in flight and sheets finished, by destination."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sheets_planned = 0
        self._run_active = False
        self._in_flight = 0
        self._processed: dict[str, int] = dict.fromkeys(DESTINATIONS, 0)
        # Per-bucket counts (not cumulative); the last slot is +Inf.
        self._bucket_counts = [0] * (len(DURATION_BUCKETS) + 1)
        self._duration_sum = 0.0
        self._duration_count = 0

    def reset_run(self, sheet_count: int) -> None:
        """Begin a directory run: reset per-run counts and mark it active."""
        with self._lock:
            self._sheets_planned = sheet_count
            self._run_active = True
            self._in_flight = 0
            self._processed = dict.fromkeys(DESTINATIONS, 0)
            self._bucket_counts = [0] * (len(DURATION_BUCKETS) + 1)
            self._duration_sum = 0.0
            self._duration_count = 0

    def close_run(self) -> None:
        with self._lock:
            self._run_active = False

    def update_sheet_started(self) -> None:
        with self._lock:
            self._in_flight += 1

    def update_sheet_finished(self, destination: str, seconds: float) -> None:
        with self._lock:
            self._in_flight = max(self._in_flight - 1, 0)
            self._processed[destination] = self._processed.get(destination, 0) + 1
            self._bucket_counts[bisect_left(DURATION_BUCKETS, seconds)] += 1
            self._duration_sum += seconds
            self._duration_count += 1

    def get_snapshot(self) -> dict[str, object]:
        """The run as plain data, for the run summary file and ops snapshots."""
        with self._lock:
            return {
                "sheets_planned": self._sheets_planned,
                "sheets_processed": dict(self._processed),
                "in_flight": self._in_flight,
                "duration_seconds": {
                    "sum": round(self._duration_sum, 6),
                    "count": self._duration_count,
                },
            }

    def render_prometheus(self) -> str:
        with self._lock:
            lines = [
                *_gauge(
                    "omr_run_sheets_planned",
                    "Sheets planned for the current run.",
                    str(self._sheets_planned),
                ),
                *_gauge(
                    "omr_run_active",
                    "1 while a directory run is in progress.",
                    "1" if self._run_active else "0",
                ),
                *_gauge(
                    "omr_sheets_in_flight",
                    "Sheets being processed now.",
                    str(self._in_flight),
                ),
                "# HELP omr_sheets_processed_total Sheets finished, by destination.",
                "# TYPE omr_sheets_processed_total counter",
                *(
                    f'omr_sheets_processed_total{{destination="{destination}"}} '
                    f"{self._processed[destination]}"
                    for destination in DESTINATIONS
                ),
                "# HELP omr_sheet_duration_seconds Wall time to process one sheet.",
                "# TYPE omr_sheet_duration_seconds histogram",
                *_histogram_lines(
                    self._bucket_counts,
                    self._duration_sum,
                    self._duration_count,
                ),
            ]
        return "\n".join(lines) + "\n"


def _gauge(name: str, help_text: str, value: str) -> list[str]:
    return [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} gauge",
        f"{name} {value}",
    ]


def _histogram_lines(
    bucket_counts: list[int], duration_sum: float, duration_count: int
) -> list[str]:
    lines: list[str] = []
    cumulative = 0
    for label, bucket_count in zip(BUCKET_LABELS, bucket_counts, strict=False):
        cumulative += bucket_count
        lines.append(f'omr_sheet_duration_seconds_bucket{{le="{label}"}} {cumulative}')
    cumulative += bucket_counts[-1]
    lines.append(f'omr_sheet_duration_seconds_bucket{{le="+Inf"}} {cumulative}')
    lines.append(f"omr_sheet_duration_seconds_sum {duration_sum:.6f}")
    lines.append(f"omr_sheet_duration_seconds_count {duration_count}")
    return lines


RUN_METRICS = RunMetrics()
