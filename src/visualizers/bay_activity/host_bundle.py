# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Export paint rules for offline hosts (factory3d playground). Python stays oracle."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.core.run_log.plant_bays import plant_bay_host_rules
from src.schemas.defaults.config import CONFIG_DEFAULTS
from src.visualizers.bay_activity.strategies import DEFAULT_BAY_ACTIVITY_STRATEGIES

if TYPE_CHECKING:
    from pathlib import Path


def bay_activity_host_bundle() -> dict[str, object]:
    """Declarative rules + paint defaults; JS loads this and only paints."""
    outputs = CONFIG_DEFAULTS.outputs
    bay_activity = getattr(outputs, "bay_activity", None)
    low_below = getattr(bay_activity, "low_confidence_below", 0.55)
    return {
        "version": 1,
        # 1 = one bar per sorted bubble (Python plot fidelity); >1 averages consecutive means.
        "mean_bar_bin_size": 1,
        # Host paint coalesce: at most one canvas redraw per window while scrubbing/playing.
        # Scrub coalesce; growth / thr changes still paint immediately on the host.
        "plot_debounce_ms": 200,
        # How many per-field mini-plots to show (most recent fields win).
        "field_plot_slots": 6,
        "hist_buckets": 20,
        "default_low_confidence_below": float(low_below)
        if isinstance(low_below, (int, float))
        else 0.55,
        "plant_bays": plant_bay_host_rules(),
        "strategies": [
            strategy.get_host_rule() for strategy in DEFAULT_BAY_ACTIVITY_STRATEGIES
        ],
    }


def write_bay_activity_host_bundle(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(bay_activity_host_bundle(), indent=2) + "\n", encoding="utf-8"
    )
    return path
