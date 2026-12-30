# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Writes CPython results for the arc-length destinations; the TS replay checks them exactly."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.utils.contour_arc import arc_length_destinations

FIXTURE = (
    Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "contour_arc_cases.jsonl"
)
CASE_COUNT = 300


def _point_json(point: LayoutPoint) -> dict[str, float]:
    return {"x": point.x, "y": point.y}


def _random_point(rng: random.Random) -> LayoutPoint:
    return LayoutPoint(float(rng.randint(0, 900)), float(rng.randint(0, 900)))


def _success_case(
    source: list[LayoutPoint], line_start: LayoutPoint, line_end: LayoutPoint
) -> dict[str, object]:
    max_points = len(source)
    return {
        "source": [_point_json(point) for point in source],
        "start": _point_json(line_start),
        "end": _point_json(line_end),
        "maxPoints": max_points,
        "expected": [
            _point_json(point)
            for point in arc_length_destinations(
                source, line_start, line_end, max_points
            )
        ],
    }


def _random_cases(rng: random.Random) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    while len(cases) < CASE_COUNT:
        source = [_random_point(rng) for _ in range(rng.randint(2, 40))]
        line_start = _random_point(rng)
        line_end = _random_point(rng)
        # A zero-length contour or line divides by zero in Python; those inputs are not valid.
        if len({(p.x, p.y) for p in source}) < 2 or line_start == line_end:
            continue
        cases.append(_success_case(source, line_start, line_end))
    return cases


def _error_cases() -> list[dict[str, object]]:
    line_start = LayoutPoint(0.0, 5.0)
    line_end = LayoutPoint(100.0, 5.0)
    return [
        {
            "source": [],
            "start": _point_json(line_start),
            "end": _point_json(line_end),
            "maxPoints": 2,
            "error": "ValueError",
        },
        {
            "source": [
                _point_json(LayoutPoint(0.0, 0.0)),
                _point_json(LayoutPoint(10.0, 0.0)),
                _point_json(LayoutPoint(20.0, 0.0)),
            ],
            "start": _point_json(LayoutPoint(0.0, 0.0)),
            "end": _point_json(LayoutPoint(20.0, 0.0)),
            "maxPoints": 2,
            "error": "RuntimeError",
        },
        {
            "source": [_point_json(LayoutPoint(4.0, 4.0))] * 2,
            "start": _point_json(LayoutPoint(0.0, 5.0)),
            "end": _point_json(LayoutPoint(100.0, 5.0)),
            "maxPoints": 2,
            "error": "ValueError",
        },
        {
            "source": [
                _point_json(LayoutPoint(0.0, 0.0)),
                _point_json(LayoutPoint(3.0, 4.0)),
            ],
            "start": _point_json(LayoutPoint(7.0, 5.0)),
            "end": _point_json(LayoutPoint(7.0, 5.0)),
            "maxPoints": 2,
            "error": "ValueError",
        },
    ]


def _cases() -> list[dict[str, object]]:
    rng = random.Random(20261207)  # noqa: S311 - reproducible test data
    cases = _random_cases(rng)
    cases.append(
        _success_case(
            [LayoutPoint(0.0, 0.0), LayoutPoint(3.0, 4.0)],
            LayoutPoint(0.0, 5.0),
            LayoutPoint(100.0, 5.0),
        )
    )
    return cases + _error_cases()


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(case, sort_keys=True) for case in _cases()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
