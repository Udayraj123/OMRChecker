# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Parallel map waves over pure bubble PassPlan ops (not ported; ThreadPool stays here)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from src.algorithm.template.detection.bubbles_threshold.bubble_pass_schedule import (
    BubbleScheduleResult,
    contribution_from_decision,
    detect_bubble_field,
    interpret_bubble_field,
    reduce_bubble_file_context,
    schedule_bubble_sheet,
)
from src.algorithm.template.detection.bubbles_threshold.sheet_decisions import (
    FieldDecision,
    SheetDecisions,
)
from src.algorithm.template.detection.schedule.aggregates_bag import (
    bag_extend,
    empty_bag,
)
from src.algorithm.template.detection.schedule.pass_plan import (
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_REDUCE,
)

# Match src/core/run_log/events.py (keep detection free of core imports).
KIND_FIELD_OP = "field.op"
KIND_FILE_REDUCE = "file.reduce.finished"

if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
        SheetThresholding,
    )
    from src.algorithm.template.detection.bubbles_threshold.sheet_decisions import (
        FieldMeans,
    )


def _field_events_for(
    partials: Sequence[FieldMeans], decided: Sequence[FieldDecision]
) -> list[dict[str, str | int | dict[str, str]]]:
    events: list[dict[str, str | int | dict[str, str]]] = []
    seq = 0
    for partial in partials:
        seq += 1
        events.append(
            {
                "kind": KIND_FIELD_OP,
                "seq": seq,
                "phase": PHASE_DETECT,
                "field_id": partial.label,
                "pass_index": 0,
                "attrs": {},
            }
        )
    seq += 1
    events.append(
        {
            "kind": KIND_FILE_REDUCE,
            "seq": seq,
            "phase": PHASE_REDUCE,
            "field_id": "*",
            "pass_index": 1,
            "attrs": {},
        }
    )
    for decision in decided:
        seq += 1
        events.append(
            {
                "kind": KIND_FIELD_OP,
                "seq": seq,
                "phase": PHASE_INTERPRET,
                "field_id": decision.label,
                "pass_index": 2,
                "attrs": {},
            }
        )
    return events


def schedule_bubble_sheet_parallel(
    fields: Sequence[FieldMeans],
    thresholding: SheetThresholding,
    empty_value: str,
    *,
    max_parallel_fields: int,
) -> BubbleScheduleResult:
    """Same answers as sequential ``schedule_bubble_sheet`` when workers > 1."""
    if max_parallel_fields <= 1:
        return schedule_bubble_sheet(fields, thresholding, empty_value)

    with ThreadPoolExecutor(max_workers=max_parallel_fields) as pool:
        partials = list(pool.map(detect_bubble_field, fields))
    context = reduce_bubble_file_context(partials, thresholding)

    def interpret_one(partial: FieldMeans) -> FieldDecision:
        return interpret_bubble_field(partial, context, thresholding, empty_value)

    with ThreadPoolExecutor(max_workers=max_parallel_fields) as pool:
        decided = list(pool.map(interpret_one, partials))

    bag = bag_extend(
        empty_bag(),
        [contribution_from_decision(item) for item in decided],
    )
    decisions = SheetDecisions(
        context.thresholds.file_level_fallback_threshold,
        context.thresholds.outlier_deviation_threshold_for_file,
        decided,
    )
    return BubbleScheduleResult(
        decisions, bag, context, _field_events_for(partials, decided)
    )
