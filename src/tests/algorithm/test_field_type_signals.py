# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field-type signal adapters: real attrs only, registry open for new types."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    FieldConfidenceReport,
    GapSeparationConfidenceScorer,
    ThresholdingConfidenceParams,
    bubble_field_confidence_report,
    bubble_field_confidence_score,
    bubble_sheet_confidence_score,
)
from src.algorithm.template.detection.signals import (
    detection_signal_attrs,
    signal_adapter_for,
)
from src.processors.constants import FieldDetectionType
from src.tests.typed_access import as_dict


def test_bubbles_adapter_emits_mean_summary() -> None:
    detection = SimpleNamespace(
        field_bubble_means=[
            SimpleNamespace(mean_value=120.0),
            SimpleNamespace(mean_value=140.0),
        ]
    )
    attrs = as_dict(
        detection_signal_attrs(FieldDetectionType.BUBBLES_THRESHOLD, detection)
    )
    assert attrs["strategy"] == "bubbles_threshold"
    assert attrs["mean_avg"] == 130.0
    assert "bubble_means" not in attrs
    assert "mean_count" not in attrs
    assert attrs["bubble_items"][0]["mean"] == 120.0
    assert attrs["bubble_items"][1]["mean"] == 140.0
    assert isinstance(attrs["confidence"], float)
    assert 0.0 <= float(attrs["confidence"]) <= 1.0
    assert isinstance(attrs["confidence_min_bubble"], float)
    assert attrs["confidence_max_jump"] == 20.0
    assert attrs["confidence_split_mean"] == 130.0


def test_bubbles_reduce_emits_sorted_means_for_plot() -> None:
    from src.algorithm.template.detection.signals.bubbles import (  # noqa: PLC0415
        BubblesThresholdSignalAdapter,
    )

    field_means = [
        SimpleNamespace(mean_value=200.0),
        SimpleNamespace(mean_value=80.0),
        SimpleNamespace(mean_value=195.0),
    ]
    bubbles_runner = SimpleNamespace(
        get_file_level_interpretation_aggregates=lambda: {
            "file_level_fallback_threshold": 140.0,
            "outlier_deviation_threshold_for_file": 10.0,
        },
        get_file_level_detection_aggregates=lambda: {
            "field_label_wise_aggregates": {
                "q1": {"field_bubble_means": field_means},
            }
        },
    )
    runner = SimpleNamespace(
        field_detection_type_file_runners={
            FieldDetectionType.BUBBLES_THRESHOLD: bubbles_runner,
        },
        tuning_config=SimpleNamespace(
            thresholding={},
            outputs=SimpleNamespace(
                bay_activity=SimpleNamespace(low_confidence_below=0.55)
            ),
        ),
    )
    attrs = as_dict(BubblesThresholdSignalAdapter().reduce_attrs(cast("Any", runner)))
    assert "sorted_bubble_means" not in attrs
    assert [row["mean"] for row in attrs["sorted_bubble_items"]] == [
        80.0,
        195.0,
        200.0,
    ]
    assert attrs["file_level_fallback_threshold"] == 140.0
    assert isinstance(attrs["debug_threshold"], float)
    assert attrs["sheet_confidence"] is not None


def test_bubble_confidence_rises_with_clear_gap() -> None:
    ambiguous = bubble_field_confidence_score([200.0, 201.0, 202.0, 203.0])
    clear = bubble_field_confidence_score([80.0, 200.0, 201.0, 202.0])
    assert clear > ambiguous
    assert clear >= 0.55


def test_per_bubble_clarity_marks_dark_side() -> None:
    report = bubble_field_confidence_report([70.0, 190.0, 195.0, 200.0])
    sides = {bubble.mean_value: bubble.mark_state for bubble in report.bubbles}
    assert sides[70.0] == "marked"
    assert sides[200.0] == "unmarked"
    assert report.min_bubble_clarity <= report.confidence


def test_sheet_confidence_averages_fields() -> None:
    sheet = bubble_sheet_confidence_score(
        [
            [80.0, 200.0, 201.0, 202.0],
            [200.0, 201.0, 202.0, 203.0],
        ]
    )
    clear = bubble_field_confidence_score([80.0, 200.0, 201.0, 202.0])
    ambiguous = bubble_field_confidence_score([200.0, 201.0, 202.0, 203.0])
    # score_sheet re-rounds the mean of already-rounded field scores.
    assert abs(sheet - round((clear + ambiguous) / 2, 4)) < 1e-9
    assert clear > sheet > ambiguous


def test_scorer_protocol_is_injectable() -> None:
    class AlwaysHalf:
        def score_field(
            self,
            mean_values: list[float],
            params: ThresholdingConfidenceParams,
        ) -> FieldConfidenceReport:
            del mean_values, params
            return FieldConfidenceReport(0.5, 0.0, None, ())

        def score_sheet(self, field_confidences: list[float]) -> float:
            return 0.5 if field_confidences else 0.0

    report = bubble_field_confidence_report([1.0, 2.0, 100.0], scorer=AlwaysHalf())
    assert report.confidence == 0.5
    assert GapSeparationConfidenceScorer().score_sheet([0.2, 0.8]) == 0.5


def test_ocr_adapter_emits_confidence() -> None:
    detection = SimpleNamespace(
        detections=[
            SimpleNamespace(confident_score=0.91, detected_text="ABC"),
        ]
    )
    attrs = detection_signal_attrs(FieldDetectionType.OCR, detection)
    assert attrs["strategy"] == "ocr"
    assert attrs["confidence"] == 0.91
    assert attrs["text_len"] == 3
    assert attrs["detected_text"] == "ABC"


def test_barcode_adapter_empty_when_no_read() -> None:
    detection = SimpleNamespace(detections=[])
    attrs = detection_signal_attrs(FieldDetectionType.BARCODE_QR, detection)
    assert attrs == {
        "strategy": "barcode",
        "text_attempted": False,
        "detected_text": "",
    }


def test_every_known_field_type_has_a_signal_adapter() -> None:
    for field_type in (
        FieldDetectionType.BUBBLES_THRESHOLD,
        FieldDetectionType.OCR,
        FieldDetectionType.BARCODE_QR,
    ):
        assert signal_adapter_for(field_type) is not None
