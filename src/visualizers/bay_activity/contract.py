# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bay-activity strategy contract: project run-event attrs into paint-ready layers.

The scheduler owns bay assignment and cursor filtering. Each strategy owns how its
field-detection (or stage) attrs become signals and cut lines — never invents
thresholds that were not emitted on the trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ActivitySignal:
    """One finished field / stage sample for a histogram or swipe cut."""

    seq: int
    value: float
    unit: str
    label: str | None = None
    name: str | None = None
    confidence: float | None = None
    confidence_min_bubble: float | None = None
    confidence_split_mean: float | None = None


@dataclass(frozen=True)
class ActivityCut:
    """Decision / threshold line in the same unit as sibling signals."""

    seq: int
    value: float
    unit: str
    label: str


@dataclass(frozen=True)
class StrategyActivity:
    """One strategy's contribution to a bay panel at a cursor."""

    strategy_id: str
    title: str
    signals: list[ActivitySignal] = field(default_factory=list)
    cuts: list[ActivityCut] = field(default_factory=list)
    color: str = "#38bdf8"
    normalize_mode: str = "mean_0_255"
    low_confidence_below: float | None = None


class BayActivityStrategy(Protocol):
    """Pluggable collector for one field-detection family or stage."""

    strategy_id: str
    bay_ids: frozenset[str]
    title: str
    color: str
    normalize_mode: str

    def collect_layer(
        self, events: list[dict[str, object]], cursor: int, bay_id: str
    ) -> StrategyActivity:
        """Return activity for ``bay_id`` using events with ``seq <= cursor``."""
        ...

    def get_host_rule(self) -> dict[str, object]:
        """JSON rule for offline hosts (generic collector; no duplicated formulas)."""
        ...
