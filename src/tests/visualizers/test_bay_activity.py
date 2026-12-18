# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bay-activity scheduler: strategies project attrs; host does not invent cuts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from src.visualizers.bay_activity import (
    BayActivityScheduler,
    StrategyActivity,
    bay_activity_host_bundle,
    project_bay_activity,
    write_bay_activity_host_bundle,
)

if TYPE_CHECKING:
    from pathlib import Path


def _events() -> list[dict[str, object]]:
    return [
        {
            "seq": 1,
            "kind": "omr.file.detection.bubbles_threshold",
            "status": "finished",
            "field_id": "q1",
            "attrs": {
                "strategy": "bubbles_threshold",
                "mean_avg": 110.0,
                "bubble_means": [100.0, 120.0],
                "bubble_items": [
                    {"mean": 100.0, "field": "q1", "name": "q1_A", "bubble": "A"},
                    {"mean": 120.0, "field": "q1", "name": "q1_B", "bubble": "B"},
                ],
                "confidence": 0.82,
                "confidence_min_bubble": 0.7,
                "confidence_split_mean": 140.0,
            },
        },
        {
            "seq": 2,
            "kind": "omr.file.interpretation.ocr",
            "status": "finished",
            "field_id": "roll",
            "attrs": {
                "phase": "produce",
                "strategy": "ocr",
                "confidence": 0.88,
            },
        },
        {
            "seq": 3,
            "kind": "omr.file.interpretation.bubbles_threshold.threshold_calculation",
            "status": "finished",
            "attrs": {
                "strategy": "bubbles_threshold",
                "file_level_fallback_threshold": 175.5,
                "debug_threshold": 160.0,
                "low_confidence_below": 0.55,
                "sheet_confidence": 0.71,
                "sorted_bubble_means": [110.0, 140.0, 200.0, 210.0],
                "sorted_bubble_items": [
                    {"mean": 110.0, "field": "q1", "name": "q1_A", "bubble": "A"},
                    {"mean": 140.0, "field": "q2", "name": "q2_A", "bubble": "A"},
                    {"mean": 200.0, "field": "q2", "name": "q2_B", "bubble": "B"},
                    {"mean": 210.0, "field": "q3", "name": "q3_A", "bubble": "A"},
                ],
            },
        },
        {
            "seq": 4,
            "kind": "omr.file.evaluation.score_calculation",
            "status": "finished",
            "duration_s": 0.02,
            "attrs": {"score": 12.5, "question_count": 10},
        },
        {
            "seq": 5,
            "kind": "omr.file.evaluation.explanation_generation",
            "status": "finished",
            "attrs": {
                "has_meta": True,
                "explanation_ready": 1.0,
                "score": 12.5,
                "question_count": 10,
            },
        },
    ]


def test_scheduler_splits_detect_and_interpret() -> None:
    frame = project_bay_activity(_events(), cursor=5)
    assert [layer["strategy_id"] for layer in frame["detect"]] == [
        "bubbles_detection",
        "bubbles_fill_pct",
    ]
    detect = frame["detect"][0]
    assert [signal["value"] for signal in detect["signals"]] == [100.0, 120.0]
    assert detect["signals"][0]["label"] == "q1"
    assert detect["signals"][0]["confidence"] == 0.82
    fill = frame["detect"][1]
    assert fill["signals"][0]["value"] == pytest.approx((255.0 - 100.0) / 255.0)

    fields_frame = frame.get("collector") or frame.get("fields") or frame["answers"]
    interpret_ids = [layer["strategy_id"] for layer in fields_frame]
    assert interpret_ids == ["bubbles_threshold", "text_confidence"]
    bubbles = fields_frame[0]
    assert [signal["value"] for signal in bubbles["signals"]] == [
        110.0,
        140.0,
        200.0,
        210.0,
    ]
    thr_cuts = [cut for cut in bubbles["cuts"] if cut["label"] == "thr"]
    assert thr_cuts[0]["value"] == 175.5
    thr2_cuts = [cut for cut in bubbles["cuts"] if cut["label"] == "thr2"]
    assert thr2_cuts[0]["value"] == 160.0
    sheet_cuts = [cut for cut in bubbles["cuts"] if cut["label"] == "sheet_confidence"]
    assert sheet_cuts
    assert sheet_cuts[0]["value"] == 0.71
    text = fields_frame[1]
    assert text["signals"][0]["value"] == 0.88


def test_scheduler_evaluate_mirrors_score_explanation_and_confidence() -> None:
    frame = project_bay_activity(_events(), cursor=5)
    evaluate_ids = [layer["strategy_id"] for layer in frame["evaluate"]]
    assert evaluate_ids == [
        "evaluate_duration",
        "evaluate_score",
        "evaluate_explanation",
        "evaluate_sheet_confidence",
    ]
    by_id = {layer["strategy_id"]: layer for layer in frame["evaluate"]}
    assert by_id["evaluate_duration"]["signals"][0]["value"] == 0.02
    assert by_id["evaluate_score"]["signals"][0]["value"] == 12.5
    assert by_id["evaluate_explanation"]["signals"][0]["value"] == 1.0
    assert by_id["evaluate_sheet_confidence"]["signals"][0]["value"] == 0.71


def test_cursor_hides_future_strategies() -> None:
    frame = project_bay_activity(_events(), cursor=1)
    assert [layer["strategy_id"] for layer in frame["detect"]] == [
        "bubbles_detection",
        "bubbles_fill_pct",
    ]
    progressive = frame["detect"][0]
    assert [signal["value"] for signal in progressive["signals"]] == [100.0, 120.0]
    # Interpret mean-intensity fills progressively from detection means before
    # threshold_calculation; OCR / evaluate stay hidden until their events.
    fields_early = frame.get("collector") or frame.get("fields") or frame["answers"]
    assert [layer["strategy_id"] for layer in fields_early] == [
        "bubbles_threshold",
    ]
    interpret_progressive = fields_early[0]
    assert [signal["value"] for signal in interpret_progressive["signals"]] == [
        100.0,
        120.0,
    ]
    assert interpret_progressive["cuts"] == []
    assert frame["evaluate"] == []
    frame_ready = project_bay_activity(_events(), cursor=3)
    assert [layer["strategy_id"] for layer in frame_ready["detect"]] == [
        "bubbles_detection",
        "bubbles_fill_pct",
    ]
    fields_ready = (
        frame_ready.get("collector")
        or frame_ready.get("fields")
        or frame_ready["answers"]
    )
    assert [layer["strategy_id"] for layer in fields_ready] == [
        "bubbles_threshold",
        "text_confidence",
    ]
    final = fields_ready[0]
    assert [signal["value"] for signal in final["signals"]] == [
        110.0,
        140.0,
        200.0,
        210.0,
    ]
    assert final["signals"][1]["label"] == "q2"
    assert [layer["strategy_id"] for layer in frame_ready["evaluate"]] == [
        "evaluate_sheet_confidence",
    ]


def test_custom_strategy_can_be_injected() -> None:
    class StubStrategy:
        strategy_id = "stub"
        bay_ids = frozenset({"detect"})

        def collect(
            self,
            events: list[dict[str, object]],
            cursor: int,
            bay_id: str,
        ) -> StrategyActivity:
            del events, cursor, bay_id
            return StrategyActivity(
                strategy_id="stub", title="stub", signals=[], cuts=[]
            )

        def host_rule(self) -> dict[str, object]:
            return {"strategy_id": "stub", "bay_ids": ["detect"]}

    frame = BayActivityScheduler((StubStrategy(),)).project(_events(), 5)
    assert frame["detect"] == []


def test_host_bundle_lists_declarative_rules() -> None:
    bundle = bay_activity_host_bundle()
    assert bundle["version"] == 1
    assert bundle["hist_buckets"] == 20
    assert bundle["mean_bar_bin_size"] == 1
    assert bundle["plot_debounce_ms"] == 200
    assert bundle["field_plot_slots"] == 6
    assert isinstance(bundle["default_low_confidence_below"], float)
    assert isinstance(bundle["plant_bays"], dict)
    assert "no_move_kinds" in bundle["plant_bays"]
    assert "collector" in bundle["plant_bays"]["stations"]  # type: ignore[index]
    strategies = bundle["strategies"]
    assert isinstance(strategies, list)
    ids = [row["strategy_id"] for row in strategies]  # type: ignore[index]
    assert ids == [
        "bubbles_detection",
        "bubbles_fill_pct",
        "bubbles_threshold",
        "text_confidence",
        "evaluate_duration",
        "evaluate_score",
        "evaluate_explanation",
        "evaluate_sheet_confidence",
    ]
    detect = next(
        row
        for row in strategies
        if row["strategy_id"] == "bubbles_detection"  # type: ignore[index]
    )
    assert detect["bay_ids"] == ["detect"]
    assert detect["signal_match"]["items_attr"] == "bubble_items"
    bubbles = next(
        row
        for row in strategies
        if row["strategy_id"] == "bubbles_threshold"  # type: ignore[index]
    )
    assert bubbles["bay_ids"] == ["answers", "collector", "fields", "interpret"]
    assert bubbles["signal_match"]["items_attr"] == "sorted_bubble_items"
    assert bubbles["signal_match"]["values_attr"] is None
    assert bubbles["signal_match"]["items_attr"] == "sorted_bubble_items"
    assert bubbles["signal_match"]["latest_event_only"] is True
    assert bubbles["signal_match"]["progressive_kind_prefixes"] == [
        "omr.file.detection.bubbles_threshold",
    ]
    assert bubbles["signal_match"]["progressive_items_attr"] == "bubble_items"
    assert any(
        cut["attr"] == "file_level_fallback_threshold"
        for cut in bubbles["cut_matches"]  # type: ignore[index]
    )
    assert any(
        cut["attr"] == "debug_threshold"
        for cut in bubbles["cut_matches"]  # type: ignore[index]
    )


def test_write_host_bundle_round_trip(tmp_path: Path) -> None:
    path = write_bay_activity_host_bundle(tmp_path / "bay_activity_host.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == bay_activity_host_bundle()
