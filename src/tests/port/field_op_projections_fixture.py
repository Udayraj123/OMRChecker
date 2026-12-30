# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle for ts/src/app/field_op_projections.ts (field count + duration histograms)."""

from __future__ import annotations

import json
from pathlib import Path

from src.core.run_log.events import (
    project_field_op_counts,
    project_field_op_duration_histogram,
)
from src.core.run_log.kinds import detection_kind, interpretation_kind
from src.processors.constants import FieldDetectionType

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "field_op_projections_cases.json"
)

DETECT = detection_kind(FieldDetectionType.BUBBLES_THRESHOLD)
INTERPRET = interpretation_kind(FieldDetectionType.BUBBLES_THRESHOLD)

COUNTS_EVENTS: list[dict[str, object]] = [
    {"seq": 1, "kind": DETECT, "status": "finished", "field_id": "a"},
    {"seq": 2, "kind": DETECT, "status": "finished", "field_id": "b"},
    {
        "seq": 3,
        "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        "status": "finished",
    },
    {"seq": 4, "kind": INTERPRET, "status": "finished", "field_id": "a"},
    {
        "seq": 5,
        "kind": INTERPRET,
        "status": "finished",
        "field_id": "c",
        "attrs": {"phase": "produce"},
    },
]

HISTOGRAM_EVENTS: list[dict[str, object]] = [
    {
        "seq": 1,
        "kind": DETECT,
        "status": "finished",
        "field_id": "a",
        "duration_s": 0.0005,
    },
    {
        "seq": 2,
        "kind": DETECT,
        "status": "finished",
        "field_id": "b",
        "duration_s": 0.012,
    },
    {
        "seq": 3,
        "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        "status": "finished",
        "duration_s": 0.04,
    },
    {
        "seq": 4,
        "kind": INTERPRET,
        "status": "finished",
        "field_id": "a",
        "duration_s": 0.2,
    },
    {"seq": 5, "kind": INTERPRET, "status": "finished", "field_id": "b"},
    {
        "seq": 6,
        "kind": INTERPRET,
        "status": "finished",
        "field_id": "c",
        "duration_s": 2.0,
        "attrs": {"phase": "produce"},
    },
]

BOUND_EDGE_EVENTS: list[dict[str, object]] = [
    {
        "seq": 1,
        "kind": DETECT,
        "status": "finished",
        "field_id": "a",
        "duration_s": 0.025,
    },
]


def build_cases() -> dict[str, object]:
    return {
        "counts": {
            "events": COUNTS_EVENTS,
            "expected": project_field_op_counts(COUNTS_EVENTS),
            "cursor": 3,
            "expected_at_cursor": project_field_op_counts(COUNTS_EVENTS, cursor=3),
        },
        "histogram": {
            "events": HISTOGRAM_EVENTS,
            "expected": project_field_op_duration_histogram(HISTOGRAM_EVENTS),
        },
        "bound_edge": {
            "events": BOUND_EDGE_EVENTS,
            "expected": project_field_op_duration_histogram(BOUND_EDGE_EVENTS),
        },
    }


def write_fixture() -> Path:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(build_cases(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return FIXTURE
