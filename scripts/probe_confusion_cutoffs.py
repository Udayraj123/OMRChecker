# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Report how often candidate confusion cutoffs flag fields in factory samples.

Reads exported ``run_events.ndjson`` traces; each interpreted bubble field is
scored against its decision threshold (local, else file fallback). Prints, per
sample, the share of fields with at least one bubble closer to the threshold
than ``multiplier x GLOBAL_THRESHOLD_MARGIN``, next to the share of
low-confidence fields, so a cutoff can be chosen on real data.

Usage: PYTHONPATH=. uv run python scripts/probe_confusion_cutoffs.py [trace.ndjson[.gz] ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.core.run_log.events import read_run_events
from src.schemas.defaults.config import CONFIG_DEFAULTS

REPO = Path(__file__).resolve().parents[1]
FACTORY_TRACES = REPO / "docs" / "v2" / "samples" / "factory"
INTERPRETATION_KIND = "omr.file.interpretation.bubbles_threshold"
MULTIPLIERS = (0.2, 0.3, 0.55, 1.0)
LOW_CONFIDENCE_BELOW = 0.55


def _field_rows(trace: Path) -> list[tuple[float, list[float], float]]:
    """(decision threshold, bubble means, field confidence) per interpreted field."""
    rows: list[tuple[float, list[float], float]] = []
    for event in read_run_events(trace):
        if (
            event.get("kind") != INTERPRETATION_KIND
            or event.get("status") != "finished"
            or not event.get("field_id")
        ):
            continue
        attrs = event.get("attrs") or {}
        threshold = attrs.get(
            "local_threshold_for_field", attrs.get("file_level_fallback_threshold")
        )
        means = [item["mean"] for item in attrs.get("bubble_items") or []]
        confidence = attrs.get("confidence")
        if threshold is None or not means or confidence is None:
            continue
        rows.append((float(threshold), means, float(confidence)))
    return rows


def _share(count: int, total: int) -> str:
    return f"{100 * count / total:5.1f}%"


def probe(trace: Path, margin: float) -> str | None:
    rows = _field_rows(trace)
    if not rows:
        return None
    cells = [
        f"x{multiplier}:"
        + _share(
            sum(
                any(abs(mean - threshold) < multiplier * margin for mean in means)
                for threshold, means, _ in rows
            ),
            len(rows),
        )
        for multiplier in MULTIPLIERS
    ]
    low = sum(confidence < LOW_CONFIDENCE_BELOW for _, _, confidence in rows)
    cells.append(f"conf<{LOW_CONFIDENCE_BELOW}:" + _share(low, len(rows)))
    return f"{trace.name:<55}{len(rows):>6} fields  " + "  ".join(cells)


def main(argv: list[str]) -> None:
    margin = float(CONFIG_DEFAULTS.thresholding.GLOBAL_THRESHOLD_MARGIN)
    traces = [Path(arg) for arg in argv] or sorted(FACTORY_TRACES.glob("*.ndjson.gz"))
    for trace in traces:
        line = probe(trace, margin)
        if line:
            sys.stdout.write(line + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
