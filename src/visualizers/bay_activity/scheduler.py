# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Central bay-activity driver: schedules registered strategies per bay."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from src.visualizers.bay_activity.strategies import DEFAULT_BAY_ACTIVITY_STRATEGIES

if TYPE_CHECKING:
    from src.visualizers.bay_activity.contract import (
        BayActivityStrategy,
        StrategyActivity,
    )


class BayActivityScheduler:
    """DIP: depends on ``BayActivityStrategy`` protocols, not concrete field types."""

    def __init__(
        self, strategies: tuple[BayActivityStrategy, ...] | None = None
    ) -> None:
        self._strategies = strategies or DEFAULT_BAY_ACTIVITY_STRATEGIES

    def project(
        self, events: list[dict[str, object]], cursor: int
    ) -> dict[str, list[dict[str, object]]]:
        """Bay id → list of strategy activity dicts (JSON-friendly for hosts)."""
        bay_ids = sorted(
            {bay for strategy in self._strategies for bay in strategy.bay_ids}
        )
        result: dict[str, list[dict[str, object]]] = {}
        for bay_id in bay_ids:
            layers = self.layers_for_bay(events, cursor, bay_id)
            active = [layer for layer in layers if layer.signals or layer.cuts]
            result[bay_id] = [_activity_to_dict(layer) for layer in active]
        return result

    def layers_for_bay(
        self, events: list[dict[str, object]], cursor: int, bay_id: str
    ) -> list[StrategyActivity]:
        layers: list[StrategyActivity] = []
        for strategy in self._strategies:
            if bay_id not in strategy.bay_ids:
                continue
            layers.append(strategy.collect(events, cursor, bay_id))
        return layers


def project_bay_activity(
    events: list[dict[str, object]],
    cursor: int,
    *,
    strategies: tuple[BayActivityStrategy, ...] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Module-level entry used by ``factory3d.v1`` frame projection."""
    return BayActivityScheduler(strategies).project(events, cursor)


def _activity_to_dict(layer: StrategyActivity) -> dict[str, object]:
    confidences = [
        signal.confidence for signal in layer.signals if signal.confidence is not None
    ]
    splits = sorted(
        signal.confidence_split_mean
        for signal in layer.signals
        if signal.confidence_split_mean is not None
    )
    sheet_cuts = [cut.value for cut in layer.cuts if cut.label == "sheet_confidence"]
    mean_confidence = (
        round(sum(confidences) / len(confidences), 4) if confidences else None
    )
    median_split = splits[len(splits) // 2] if splits else None
    sheet_confidence = sheet_cuts[-1] if sheet_cuts else None
    return {
        "strategy_id": layer.strategy_id,
        "title": layer.title,
        "color": layer.color,
        "normalize_mode": layer.normalize_mode,
        "low_confidence_below": layer.low_confidence_below,
        "mean_confidence": mean_confidence,
        "median_split_mean": median_split,
        "sheet_confidence": sheet_confidence,
        "signals": [asdict(signal) for signal in layer.signals],
        "cuts": [asdict(cut) for cut in layer.cuts],
    }
