# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-sheet contributions bag: map waves append; reduce/coordinator merges.

Keeps growing aggregates out of the frozen BubbleFileContext so field workers
can run without mutating shared threshold state.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.checked_access import contains, set_key

_ANSWER_PHASES = ["interpret", "produce"]


@dataclass(frozen=True)
class FieldContribution:
    field_id: str
    field_label: str
    kind: str
    phase: str
    value: str
    confidence_metrics: dict[str, object]
    is_multi_marked: bool


@dataclass(frozen=True)
class AggregatesBag:
    """Immutable bag; extend by returning a new instance from ``bag_extend``."""

    contributions: list[FieldContribution]


def empty_bag() -> AggregatesBag:
    return AggregatesBag([])


def bag_extend(
    bag: AggregatesBag, contributions: list[FieldContribution]
) -> AggregatesBag:
    return AggregatesBag([*bag.contributions, *contributions])


def values_by_label(bag: AggregatesBag) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in bag.contributions:
        if contains(item.phase, _ANSWER_PHASES):
            set_key(result, item.field_label, item.value)
    return result


def confidence_by_label(bag: AggregatesBag) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for item in bag.contributions:
        if contains(item.phase, _ANSWER_PHASES):
            set_key(result, item.field_label, item.confidence_metrics)
    return result


def any_multi_marked(bag: AggregatesBag) -> bool:
    for item in bag.contributions:
        if contains(item.phase, _ANSWER_PHASES) and item.is_multi_marked is True:
            return True
    return False
