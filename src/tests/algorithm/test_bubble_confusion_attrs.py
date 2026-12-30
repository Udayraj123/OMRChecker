# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Interpretation attrs carry per-bubble confusion against the decision threshold."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    FILL_GRAYNESS_CUTOFF,
    FILL_GRAYNESS_REACH_MARGINS,
)
from src.algorithm.template.detection.signals import interpretation_signal_attrs
from src.core.run_log.events import read_run_events
from src.processors.constants import FieldDetectionType
from src.tests.typed_access import as_dict, as_list

FIXTURES = (
    Path(__file__).resolve().parents[3] / "docs/v2/factory3d-app/src/fixtures/confusion"
)


def _interpretation(
    means: list[float],
    local: float,
    fallback: float,
    margin: float,
) -> SimpleNamespace:
    return SimpleNamespace(
        field=SimpleNamespace(field_label="q1"),
        field_bubble_means=[SimpleNamespace(mean_value=mean) for mean in means],
        local_threshold_for_field=local,
        file_level_fallback_threshold=fallback,
        tuning_config=SimpleNamespace(
            thresholding=SimpleNamespace(GLOBAL_THRESHOLD_MARGIN=margin)
        ),
    )


def _attrs(interpretation: SimpleNamespace) -> dict[str, object]:
    return as_dict(
        interpretation_signal_attrs(
            FieldDetectionType.BUBBLES_THRESHOLD, interpretation
        )
    )


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.stem)
def test_fixture_bubbles_are_flagged_as_expected(path: Path) -> None:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    threshold = fixture["decision_threshold"]
    attrs = _attrs(
        _interpretation(
            fixture["means"], threshold, 999.0, fixture["global_threshold_margin"]
        )
    )
    items = [as_dict(item) for item in as_list(attrs["bubble_items"])]
    assert [item["in_confusion_zone"] for item in items] == fixture[
        "expected_in_confusion_zone"
    ]
    assert attrs["confusion_cutoff"] == fixture["global_threshold_margin"]


def test_items_keep_detection_fields_and_add_domain_fields() -> None:
    attrs = _attrs(_interpretation([100.0, 152.0], 150.0, 150.0, 10.0))
    first, second = (as_dict(item) for item in as_list(attrs["bubble_items"]))
    assert first["mean"] == 100.0
    assert first["fill_pct"] == round((255.0 - 100.0) / 255.0, 4)
    assert first["field"] == "q1"
    assert (first["mark_state"], first["threshold_clarity"]) == ("marked", 1.0)
    assert (second["mark_state"], second["threshold_clarity"]) == ("unmarked", 0.2)
    assert second["in_confusion_zone"] is True


def test_decision_threshold_is_local_else_file_fallback() -> None:
    local_missing = _interpretation([152.0], 0.0, 150.0, 10.0)
    local_missing.local_threshold_for_field = None
    items = as_list(_attrs(local_missing)["bubble_items"])
    assert as_dict(items[0])["in_confusion_zone"] is True

    # local threshold far from the mean, fallback near it: local wins
    far_local = _attrs(_interpretation([152.0], 100.0, 150.0, 10.0))
    assert as_dict(as_list(far_local["bubble_items"])[0])["in_confusion_zone"] is False


def test_existing_threshold_attrs_are_unchanged() -> None:
    attrs = _attrs(_interpretation([100.0], 150.123, 140.456, 10.0))
    assert attrs["local_threshold_for_field"] == 150.12
    assert attrs["file_level_fallback_threshold"] == 140.46


GOLDENS = Path(__file__).resolve().parent / "goldens" / "bubble_confusion_attrs"


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("*.json")), ids=lambda p: p.stem)
def test_attr_dump_matches_golden(path: Path) -> None:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    threshold = fixture["decision_threshold"]
    attrs = _attrs(
        _interpretation(
            fixture["means"], threshold, threshold, fixture["global_threshold_margin"]
        )
    )
    golden = json.loads((GOLDENS / path.name).read_text(encoding="utf-8"))
    assert json.loads(json.dumps(attrs)) == golden


TRACE = (
    Path(__file__).resolve().parents[3]
    / "docs/v2/samples/factory/community__DomBrzezinski.ndjson.gz"
)


def _interpretation_points_with_bubbles() -> list[dict[str, object]]:
    events = read_run_events(TRACE)
    return [
        as_dict(event["attrs"])
        for event in events
        if str(event.get("kind", "")).startswith("omr.file.interpretation.bubbles")
        and event.get("status") == "finished"
        and "bubble_items" in as_dict(event.get("attrs") or {})
    ]


def test_exported_trace_confusion_matches_emitted_thresholds() -> None:
    """Real pipeline output: every flag agrees with the thresholds on the same point."""
    points = _interpretation_points_with_bubbles()
    assert points, "exported trace has no bubble interpretation points"
    confused = 0
    for attrs in points:
        cutoff = float(str(attrs["confusion_cutoff"]))
        threshold = float(str(attrs["local_threshold_for_field"]))
        for item in (as_dict(row) for row in as_list(attrs["bubble_items"])):
            mean = float(str(item["mean"]))
            distance = abs(mean - threshold)
            grayness = float(str(item["fill_grayness"]))
            reach = FILL_GRAYNESS_REACH_MARGINS * cutoff
            # means and thresholds are emitted rounded to 2 decimals
            near_an_edge = min(abs(distance - cutoff), abs(distance - reach)) <= 0.02
            if not near_an_edge:
                expected = distance < cutoff or (
                    grayness >= FILL_GRAYNESS_CUTOFF and distance < reach
                )
                assert item["in_confusion_zone"] == expected
            assert item["mark_state"] == ("marked" if mean < threshold else "unmarked")
            confused += bool(item["in_confusion_zone"])
    assert confused > 0
