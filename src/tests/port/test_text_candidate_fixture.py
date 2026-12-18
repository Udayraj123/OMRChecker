# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate for src/algorithm/template/detection/text_candidate.py (filter, sort, best read).
# Regenerate with: OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_text_candidate_fixture.py

import json
import os
import random
from pathlib import Path

from src.algorithm.template.detection.text_candidate import (
    TextCandidate,
    best_candidate,
    filter_candidates,
    sort_candidates,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "text_candidate_cases.json"
)


def _build_cases() -> list[dict[str, object]]:
    rng = random.Random(20261211)  # noqa: S311 - reproducible fixture data, not security
    thresholds = [0.0, 0.5, 0.8, 0.95, 1.0]
    scores = [0.0, 0.2, 0.5, 0.8, 0.85, 0.95, 1.0]
    cases: list[dict[str, object]] = []
    for threshold in thresholds:
        cases.append({"items": [], "threshold": threshold})
        cases.append({"items": [["only", 0.8]], "threshold": threshold})
        cases.append(
            {"items": [["a", 0.8], ["b", 0.8], ["c", 0.9]], "threshold": threshold}
        )
    for _ in range(300):
        items = [
            [f"t{index}", rng.choice(scores)] for index in range(rng.randint(0, 6))
        ]
        cases.append({"items": items, "threshold": rng.choice(thresholds)})
    for case in cases:
        candidates = [_candidate(text, score) for text, score in case["items"]]  # type: ignore[attr-defined]
        threshold = float(case["threshold"])  # type: ignore[arg-type]
        case["filtered"] = [c.text for c in filter_candidates(candidates, threshold)]
        case["sorted"] = [
            c.text for c in sort_candidates(filter_candidates(candidates, threshold))
        ]
        best = best_candidate(candidates, threshold)
        case["best"] = None if best is None else best.text
    return cases


def _candidate(text: object, score: object) -> TextCandidate:
    return TextCandidate(
        text=str(text),
        box=[[0, 0], [1, 0], [1, 1], [0, 1]],
        polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
        confidence=float(score),  # type: ignore[arg-type]
    )


def test_committed_fixture_matches_python() -> None:
    document = {"cases": _build_cases()}
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(
            json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document
