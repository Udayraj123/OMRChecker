# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bubble field schedule: detect, reduce SET thresholds, then interpret.

Pure composition over file_thresholds and decide_field. decide_sheet remains the
sequential oracle for answers. TemplateFileRunner is the production OpenCV path.
Parallelism lives in bubble_pass_parallel (not ported).
"""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003
from dataclasses import dataclass

from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    FileThresholds,
    SheetThresholding,
    file_thresholds,
)
from src.algorithm.template.detection.bubbles_threshold.sheet_decisions import (
    FieldDecision,
    FieldMeans,
    SheetDecisions,
    decide_field,
)
from src.algorithm.template.detection.bubbles_threshold.stats import mean_value_std
from src.algorithm.template.detection.schedule.aggregates_bag import (
    AggregatesBag,
    FieldContribution,
    bag_extend,
    empty_bag,
)
from src.algorithm.template.detection.schedule.pass_plan import (
    KIND_BUBBLES_THRESHOLD,
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_REDUCE,
    pass_plan_for,
)
from src.utils.checked_access import require_index

# Event kinds match src/core/run_log/kinds.py (events module stays out of the TS port).
_KIND_DETECT = "omr.file.detection.bubbles_threshold"
_KIND_INTERPRET = "omr.file.interpretation.bubbles_threshold"
_KIND_THRESHOLD = "omr.file.interpretation.bubbles_threshold.threshold_calculation"


@dataclass(frozen=True)
class BubbleFileContext:
    """Frozen after reduce. thresholds is set-once by construction."""

    thresholds: FileThresholds


@dataclass(frozen=True)
class BubbleScheduleResult:
    decisions: SheetDecisions
    bag: AggregatesBag
    context: BubbleFileContext
    field_events: list[dict[str, str | int | dict[str, str]]]


def _phases_equal(actual: list[str], expected: list[str]) -> bool:
    if len(actual) != len(expected):
        return False
    for index in range(len(actual)):
        if require_index(actual, index) != require_index(expected, index):
            return False
    return True


def detect_bubble_field(field: FieldMeans) -> FieldMeans:
    """Map-wave detect: bubble means are already sampled; return an independent copy."""
    return FieldMeans(field.label, field.bubble_values[:], field.means[:])


def reduce_bubble_file_context(
    partials: Sequence[FieldMeans], thresholding: SheetThresholding
) -> BubbleFileContext:
    field_stds = [mean_value_std(field.means) for field in partials]
    all_means = [mean for field in partials for mean in field.means]
    return BubbleFileContext(file_thresholds(field_stds, all_means, thresholding))


def interpret_bubble_field(
    partial: FieldMeans,
    context: BubbleFileContext,
    thresholding: SheetThresholding,
    empty_value: str,
) -> FieldDecision:
    return decide_field(
        partial,
        context.thresholds.outlier_deviation_threshold_for_file,
        context.thresholds.file_level_fallback_threshold,
        thresholding,
        empty_value,
    )


def contribution_from_decision(decision: FieldDecision) -> FieldContribution:
    return FieldContribution(
        decision.label,
        decision.label,
        KIND_BUBBLES_THRESHOLD,
        PHASE_INTERPRET,
        decision.value,
        {},
        decision.is_multi_marked,
    )


def _field_leaf_event(
    seq: int,
    kind: str,
    phase: str,
    field_id: str,
    pass_index: int,
) -> dict[str, str | int | dict[str, str]]:
    return {
        "kind": kind,
        "seq": seq,
        "status": "finished",
        "span_id": f"sched-{seq}",
        "field_id": field_id,
        "attrs": {"phase": phase, "pass_index": str(pass_index)},
    }


def schedule_bubble_sheet(
    fields: Sequence[FieldMeans],
    thresholding: SheetThresholding,
    empty_value: str,
) -> BubbleScheduleResult:
    """Run the bubbles schedule sequentially (map / barrier / map)."""
    plan = pass_plan_for(KIND_BUBBLES_THRESHOLD)
    expected = [PHASE_DETECT, PHASE_REDUCE, PHASE_INTERPRET]
    actual = [wave.phase for wave in plan.waves]
    if not _phases_equal(actual, expected):
        msg = "bubbles schedule waves do not match detect/reduce/interpret"
        raise RuntimeError(msg)

    partials = [detect_bubble_field(field) for field in fields]
    detect_events = [
        _field_leaf_event(index + 1, _KIND_DETECT, PHASE_DETECT, field.label, 0)
        for index, field in enumerate(fields)
    ]
    reduce_seq = len(fields) + 1
    reduce_event: dict[str, str | int | dict[str, str]] = {
        "kind": _KIND_THRESHOLD,
        "seq": reduce_seq,
        "status": "finished",
        "span_id": f"sched-{reduce_seq}",
        "attrs": {"phase": PHASE_REDUCE, "pass_index": "1"},
    }
    context = reduce_bubble_file_context(partials, thresholding)
    decided = [
        interpret_bubble_field(partial, context, thresholding, empty_value)
        for partial in partials
    ]
    interpret_events = [
        _field_leaf_event(
            reduce_seq + 1 + index,
            _KIND_INTERPRET,
            PHASE_INTERPRET,
            partial.label,
            2,
        )
        for index, partial in enumerate(partials)
    ]
    field_events = [*detect_events, reduce_event, *interpret_events]
    bag = bag_extend(
        empty_bag(),
        [contribution_from_decision(item) for item in decided],
    )
    decisions = SheetDecisions(
        context.thresholds.file_level_fallback_threshold,
        context.thresholds.outlier_deviation_threshold_for_file,
        decided,
    )
    return BubbleScheduleResult(decisions, bag, context, field_events)
