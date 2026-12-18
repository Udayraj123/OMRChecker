# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""UPSC-mock factory plant gates: 3 angles overlap on detect with rendezvous."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.tests.core.event_bay_stats import (
    bay_occupancy_stats,
    largest_run_events_ndjson,
    load_ndjson_events,
    snapshot_at_first_evaluate,
)
from src.tests.utils import run_entry_point

UPSC_SAMPLE = Path("samples/community/UPSC-mock")
ANGLE_SHEETS = frozenset({"angle-1.jpg", "angle-2.jpg", "angle-3.jpg"})


def _prepare_upsc_input(destination: Path) -> Path:
    shutil.copytree(UPSC_SAMPLE, destination)
    config_path = destination / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    processing = config.setdefault("processing", {})
    processing["max_parallel_workers"] = 3
    processing["rendezvous_at_detect"] = True
    processing["max_parallel_fields"] = 1
    outputs = config.setdefault("outputs", {})
    outputs["save_run_events"] = True
    outputs["save_run_summary"] = True
    outputs["show_image_level"] = 0
    outputs["save_image_level"] = 0
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return destination


def test_upsc_mock_three_sheets_share_detect_bay(tmp_path: Path) -> None:
    input_dir = _prepare_upsc_input(tmp_path / "upsc-input")
    output_root = tmp_path / "upsc-out"
    run_entry_point(input_dir, output_root)

    events = load_ndjson_events(largest_run_events_ndjson(output_root))
    sheets = {
        str(event.get("sheet_id"))
        for event in events
        if event.get("kind") == "omr.file.process"
        and event.get("status") == "started"
        and event.get("sheet_id")
    }
    assert sheets == ANGLE_SHEETS

    _detect_seq, _finished, max_pp, max_detect, max_inflight = bay_occupancy_stats(
        events
    )
    assert max_pp >= 2
    assert max_detect == 3
    assert max_inflight == 3

    fields_bays = {
        (event.get("attrs") or {}).get("bay")
        for event in events
        if event.get("kind") == "omr.file.process.located"
        and (event.get("attrs") or {}).get("junction")
        in {
            "collector_assembled",
            "fields_assembled",
            "answers_assembled",
            "interpretation",
        }
    }
    # Fresh emits use collector; cached factory traces may still say fields/answers.
    assert fields_bays <= {"collector", "fields", "answers", "interpret"}
    assert fields_bays

    at_first_eval = snapshot_at_first_evaluate(events)
    assert at_first_eval is not None
    # After kind tracks + collector rename, peers may already be on track.* /
    # collector when the first sheet reaches evaluate; rendezvous is covered by
    # max_detect.
    upstream_peers = sum(
        1
        for bay in at_first_eval.values()
        if bay == "detect"
        or bay in {"collector", "fields", "answers", "interpret"}
        or str(bay).startswith("track.")
    )
    assert upstream_peers >= 2

    score_attrs = [
        event.get("attrs") or {}
        for event in events
        if event.get("kind") == "omr.file.evaluation.score_calculation"
        and event.get("status") == "finished"
    ]
    assert score_attrs
    assert all(isinstance(attrs.get("score"), (int, float)) for attrs in score_attrs)
    assert all(
        isinstance(attrs.get("question_count"), int) and attrs["question_count"] > 0
        for attrs in score_attrs
    )
    assert all(isinstance(attrs.get("verdict_counts"), dict) for attrs in score_attrs)
    for attrs in score_attrs:
        sections = attrs.get("section_scores")
        assert isinstance(sections, list)
        assert len(sections) >= 2
        by_section = {row["section"]: row for row in sections}
        assert by_section["PART_A"]["question_count"] == 50
        assert by_section["PART_B"]["question_count"] == 50
        assert by_section["PART_A"]["score"] + by_section["PART_B"][
            "score"
        ] == pytest.approx(float(attrs["score"]))
    question_scored = [
        event
        for event in events
        if event.get("kind") == "omr.file.evaluation.question_scored"
        and event.get("status") == "finished"
    ]
    assert question_scored
    assert all(
        isinstance((event.get("attrs") or {}).get("delta"), (int, float))
        for event in question_scored
    )
    explanation_attrs = [
        event.get("attrs") or {}
        for event in events
        if event.get("kind") == "omr.file.evaluation.explanation_generation"
        and event.get("status") == "finished"
    ]
    assert explanation_attrs
    assert all(attrs.get("has_meta") is True for attrs in explanation_attrs)
    assert all(attrs.get("explanation_ready") == 1.0 for attrs in explanation_attrs)
