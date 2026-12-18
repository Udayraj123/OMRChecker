# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Shared bay-occupancy helpers for parallel / factory event tests."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


def bay_occupancy_stats(
    events: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, int], int, int, int]:
    """Return detect_seq, finished_seq, max_pp, max_detect, max_inflight."""
    detect_seq: dict[str, int] = {}
    finished_seq: dict[str, int] = {}
    locations: dict[str, str] = {}
    max_pp = 0
    max_detect = 0
    max_inflight = 0
    for event in events:
        sheet = str(event.get("sheet_id") or "")
        if not sheet:
            continue
        kind = event.get("kind")
        status = event.get("status")
        if kind == "omr.file.process" and status == "started":
            locations[sheet] = "ingress"
        elif kind == "omr.file.process.located":
            bay = (event.get("attrs") or {}).get("bay")
            if isinstance(bay, str):
                locations[sheet] = bay
                if bay == "detect" and sheet not in detect_seq:
                    detect_seq[sheet] = int(event["seq"])
        elif kind == "omr.file.process" and status == "finished":
            if sheet not in finished_seq:
                finished_seq[sheet] = int(event["seq"])
            locations.pop(sheet, None)
        else:
            continue
        max_pp = max(
            max_pp, sum(1 for bay in locations.values() if str(bay).startswith("pp."))
        )
        max_detect = max(
            max_detect, sum(1 for bay in locations.values() if bay == "detect")
        )
        max_inflight = max(max_inflight, len(locations))
    return detect_seq, finished_seq, max_pp, max_detect, max_inflight


def load_ndjson_events(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def largest_run_events_ndjson(output_root: Path) -> Path:
    traces = list(output_root.rglob("run_events.ndjson"))
    if not traces:
        msg = "expected run_events.ndjson"
        raise FileNotFoundError(msg)
    return max(
        traces,
        key=lambda path: sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ),
    )


def snapshot_at_first_evaluate(events: list[dict[str, Any]]) -> dict[str, str] | None:
    """Sheet→bay map when the first ``evaluate`` located fires."""
    locations: dict[str, str] = {}
    for event in events:
        sheet = str(event.get("sheet_id") or "")
        if not sheet:
            continue
        kind = event.get("kind")
        status = event.get("status")
        if kind == "omr.file.process" and status == "started":
            locations[sheet] = "ingress"
        elif kind == "omr.file.process.located":
            bay = (event.get("attrs") or {}).get("bay")
            if isinstance(bay, str):
                locations[sheet] = bay
                if bay == "evaluate":
                    return dict(locations)
        elif kind == "omr.file.process" and status == "finished":
            locations.pop(sheet, None)
    return None
