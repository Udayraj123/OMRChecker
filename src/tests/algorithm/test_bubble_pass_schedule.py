# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.algorithm.template.detection.bubbles_threshold.bubble_pass_parallel import (
    schedule_bubble_sheet_parallel,
)
from src.algorithm.template.detection.bubbles_threshold.bubble_pass_schedule import (
    BubbleFileContext,
    detect_bubble_field,
    reduce_bubble_file_context,
    schedule_bubble_sheet,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    DEFAULT_SHEET_THRESHOLDING,
)
from src.algorithm.template.detection.bubbles_threshold.sheet_decisions import (
    FieldMeans,
    decide_sheet,
)
from src.algorithm.template.detection.schedule.aggregates_bag import values_by_label
from src.core.run_log.events import project_field_wave_progress
from src.core.run_log.kinds import (
    KIND_FILE_THRESHOLD_CALCULATION,
    detection_kind,
    interpretation_kind,
)
from src.processors.constants import FieldDetectionType
from src.tests.typed_access import as_dict


def sample_fields() -> list[FieldMeans]:
    return [
        FieldMeans("q1", ["A", "B", "C", "D"], [40.0, 180.0, 185.0, 190.0]),
        FieldMeans("q2", ["A", "B", "C", "D"], [175.0, 45.0, 180.0, 182.0]),
        FieldMeans("q3", ["A", "B", "C", "D"], [170.0, 172.0, 50.0, 40.0]),
        FieldMeans("q4", ["A", "B", "C", "D"], [35.0, 178.0, 40.0, 185.0]),
        FieldMeans("q5", ["A", "B", "C", "D"], [188.0, 190.0, 42.0, 175.0]),
        FieldMeans("q6", ["A", "B", "C", "D"], [180.0, 38.0, 185.0, 40.0]),
        FieldMeans("q7", ["A", "B", "C", "D"], [45.0, 50.0, 180.0, 182.0]),
        FieldMeans("q8", ["A", "B", "C", "D"], [190.0, 185.0, 35.0, 188.0]),
    ]


def test_pass_plan_schedule_matches_decide_sheet_oracle() -> None:
    fields = sample_fields()
    via_schedule = schedule_bubble_sheet(
        fields, DEFAULT_SHEET_THRESHOLDING, empty_value="-"
    ).decisions
    via_oracle = decide_sheet(fields, DEFAULT_SHEET_THRESHOLDING, empty_value="-")
    assert via_schedule == via_oracle


def test_reduce_builds_frozen_file_context() -> None:
    partials = [detect_bubble_field(field) for field in sample_fields()]
    context = reduce_bubble_file_context(partials, DEFAULT_SHEET_THRESHOLDING)
    assert isinstance(context, BubbleFileContext)
    assert context.thresholds.file_level_fallback_threshold > 0


def test_aggregates_bag_records_interpret_contributions() -> None:
    result = schedule_bubble_sheet(
        sample_fields(), DEFAULT_SHEET_THRESHOLDING, empty_value="-"
    )
    assert len(result.bag.contributions) == len(sample_fields())
    assert set(values_by_label(result.bag)) == {
        field.label for field in sample_fields()
    }
    # Bag answers match the oracle decisions; production TemplateFileRunner still
    # keeps interpretation aggregates for metrics JS (do not converge stores yet).
    oracle = decide_sheet(sample_fields(), DEFAULT_SHEET_THRESHOLDING, empty_value="-")
    assert values_by_label(result.bag) == {
        decision.label: decision.value for decision in oracle.fields
    }


def test_parallel_schedule_matches_sequential() -> None:
    fields = sample_fields()
    sequential = schedule_bubble_sheet(
        fields, DEFAULT_SHEET_THRESHOLDING, empty_value="-"
    )
    parallel = schedule_bubble_sheet_parallel(
        fields,
        DEFAULT_SHEET_THRESHOLDING,
        empty_value="-",
        max_parallel_fields=4,
    )
    assert parallel.decisions == sequential.decisions
    assert values_by_label(parallel.bag) == values_by_label(sequential.bag)


def test_field_events_follow_detect_reduce_interpret() -> None:
    result = schedule_bubble_sheet(
        sample_fields(), DEFAULT_SHEET_THRESHOLDING, empty_value="-"
    )
    detect = detection_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    interpret = interpretation_kind(FieldDetectionType.BUBBLES_THRESHOLD)
    kinds = [event["kind"] for event in result.field_events]
    assert kinds.count(detect) == len(sample_fields())
    assert kinds.count(interpret) == len(sample_fields())
    assert kinds.count(KIND_FILE_THRESHOLD_CALCULATION) == 1
    assert kinds.index(KIND_FILE_THRESHOLD_CALCULATION) == len(sample_fields())
    progress = as_dict(project_field_wave_progress(result.field_events))
    assert progress["reduce_finished"] is True
    assert progress["waves_complete"] is True
    assert len(progress["detect_done"]) == len(sample_fields())
    assert len(progress["interpret_done"]) == len(sample_fields())
