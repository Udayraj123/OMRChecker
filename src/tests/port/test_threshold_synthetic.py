# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Synthetic threshold cases beyond the sample run, replayed by ts/src/testing/replay.test.ts.

Covers short lists, ties, duplicates and every looseness. Regenerate with:
    uv run python -c "from src.tests.port.test_threshold_synthetic import write_fixture; write_fixture()"
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from typing import TYPE_CHECKING

from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    global_threshold,
    local_threshold,
)
from src.tests.port.test_ts_port import TS_ROOT

if TYPE_CHECKING:
    from pathlib import Path

FIXTURE = TS_ROOT / "fixtures" / "threshold_synthetic.jsonl"
SEED = 20261203
CASES_PER_FUNCTION = 1500


def _means(rng: random.Random) -> list[float]:
    count = rng.randint(1, 12)
    if rng.random() < 0.3:
        palette = [float(rng.randint(0, 255)) for _ in range(3)]
        return [rng.choice(palette) for _ in range(count)]
    return [round(rng.uniform(0.0, 255.0), 2) for _ in range(count)]


def _local_case(rng: random.Random) -> dict[str, object]:
    means = _means(rng)
    args = [
        means,
        rng.uniform(0.0, 255.0),
        rng.random() < 0.5,
        rng.choice([10.0, 25.0, 30.0]),
        rng.uniform(10.0, 60.0),
        rng.uniform(0.0, 30.0),
    ]
    return {"function": "local_threshold", "args": args, "fn": local_threshold}


def _global_case(rng: random.Random) -> dict[str, object]:
    means = _means(rng)
    args = [
        means,
        rng.uniform(0.0, 255.0),
        rng.choice([10.0, 25.0, 30.0]),
        rng.uniform(5.0, 60.0),
        rng.choice([1, 2, 3]),
    ]
    return {"function": "global_threshold", "args": args, "fn": global_threshold}


def build_calls() -> list[str]:
    rng = random.Random(SEED)  # noqa: S311
    lines: list[str] = []
    for _ in range(CASES_PER_FUNCTION):
        for make in (_local_case, _global_case):
            case = make(rng)
            function = case["fn"]
            result = function(*case["args"])  # type: ignore[operator]
            payload = {
                "function": case["function"],
                "args": case["args"],
                "result": asdict(result),
            }
            lines.append(json.dumps(payload, sort_keys=True))
    return sorted(set(lines))


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(build_calls()) + "\n", encoding="utf-8")
