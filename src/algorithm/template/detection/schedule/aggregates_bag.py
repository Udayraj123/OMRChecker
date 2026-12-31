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
    label_values: dict[str, str] = {}
    for contribution in bag.contributions:
        if contains(contribution.phase, _ANSWER_PHASES):
            set_key(label_values, contribution.field_label, contribution.value)
    return label_values


def confidence_by_label(bag: AggregatesBag) -> dict[str, dict[str, object]]:
    label_confidences: dict[str, dict[str, object]] = {}
    for contribution in bag.contributions:
        if contains(contribution.phase, _ANSWER_PHASES):
            set_key(
                label_confidences,
                contribution.field_label,
                contribution.confidence_metrics,
            )
    return label_confidences


def any_multi_marked(bag: AggregatesBag) -> bool:
    for contribution in bag.contributions:
        if (
            contains(contribution.phase, _ANSWER_PHASES)
            and contribution.is_multi_marked is True
        ):
            return True
    return False
