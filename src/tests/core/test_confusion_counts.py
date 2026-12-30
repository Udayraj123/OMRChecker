# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-sheet and per-folder counts of fields and bubbles inside the confusion zone."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

from src.core.run_log.confusion_counts import project_confusion_counts
from src.core.run_log.emit_flags import should_emit_run_events
from src.tests.core.test_field_type_metrics import run_sample_with_outputs

if TYPE_CHECKING:
    from pathlib import Path

INTERPRETATION = "omr.file.interpretation.bubbles_threshold"


def _field(
    sheet: str, field: str, flags: list[bool], *, status: str = "finished"
) -> dict[str, object]:
    return {
        "kind": INTERPRETATION,
        "status": status,
        "sheet_id": sheet,
        "field_id": field,
        "attrs": {"bubble_items": [{"in_confusion_zone": flag} for flag in flags]},
    }


def test_counts_fields_and_bubbles_per_sheet_and_folder() -> None:
    events = [
        _field("a.jpg", "q1", [False, True, True]),
        _field("a.jpg", "q2", [False, False]),
        _field("b.jpg", "q1", [True]),
    ]

    assert project_confusion_counts(events) == {
        "folder": {"fields_total": 3, "fields_confused": 2, "bubbles_confused": 3},
        "sheets": {
            "a.jpg": {"fields_total": 2, "fields_confused": 1, "bubbles_confused": 2},
            "b.jpg": {"fields_total": 1, "fields_confused": 1, "bubbles_confused": 1},
        },
    }


def test_ignores_started_events_other_kinds_and_rows_without_flags() -> None:
    events = [
        _field("a.jpg", "q1", [True], status="started"),
        {
            **_field("a.jpg", "q2", [True]),
            "kind": "omr.file.detection.bubbles_threshold",
        },
        {**_field("a.jpg", "q3", []), "attrs": {"bubble_items": [{"mean": 10.0}]}},
        {**_field("a.jpg", "q4", []), "attrs": {}},
        {**_field("a.jpg", "q5", []), "field_id": ""},
    ]

    assert project_confusion_counts(events)["folder"] == {
        "fields_total": 0,
        "fields_confused": 0,
        "bubbles_confused": 0,
    }


def test_empty_run_has_zero_counts() -> None:
    assert project_confusion_counts([]) == {
        "folder": {"fields_total": 0, "fields_confused": 0, "bubbles_confused": 0},
        "sheets": {},
    }


def test_flag_alone_turns_on_event_collection() -> None:
    assert should_emit_run_events(SimpleNamespace(emit_confusion_counts=True))
    assert not should_emit_run_events(SimpleNamespace(emit_confusion_counts=False))


def test_folder_run_writes_counts_when_enabled(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"emit_confusion_counts": True})

    (summary_path,) = output_dir.rglob("run_summary.json")
    counts = json.loads(summary_path.read_text(encoding="utf-8"))["confusion_counts"]
    folder = counts["folder"]
    assert folder["fields_total"] > 0
    assert folder["fields_confused"] <= folder["fields_total"]
    assert folder["fields_total"] == sum(
        sheet["fields_total"] for sheet in counts["sheets"].values()
    )
    assert folder["bubbles_confused"] == sum(
        sheet["bubbles_confused"] for sheet in counts["sheets"].values()
    )


def test_folder_run_omits_counts_by_default(tmp_path: Path) -> None:
    output_dir = run_sample_with_outputs(tmp_path, {"save_run_summary": True})

    (summary_path,) = output_dir.rglob("run_summary.json")
    assert "confusion_counts" not in json.loads(
        summary_path.read_text(encoding="utf-8")
    )
