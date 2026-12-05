# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Writes CPython results for the corner geometry functions; the TS replay checks them exactly."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.algorithm.template.layout.layout_geometry import CornerQuad, LayoutPoint
from src.utils.corner_geometry import (
    cosine_angle,
    is_rectangle,
    order_corner_indices,
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "corner_geometry_cases.jsonl"
)
CASE_COUNT = 400
TIE_CASES = [
    [(1, 1), (0, 2), (2, 0), (3, 3)],
    [(0, 0), (5, 0), (5, 5), (0, 5)],
    [(4, 4), (4, 4), (4, 4), (4, 4)],
]


def _random_quads(seed: int) -> list[list[tuple[int, int]]]:
    rng = random.Random(seed)  # noqa: S311 - reproducible test data
    return [
        [(rng.randint(-50, 2000), rng.randint(-50, 2000)) for _ in range(4)]
        for _ in range(CASE_COUNT)
    ]


def _point_json(x: int, y: int) -> dict[str, int]:
    return {"x": x, "y": y}


def _cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for quad in _random_quads(20261203) + TIE_CASES:
        first, second, third, fourth = quad
        points = [LayoutPoint(x, y) for x, y in quad]
        corners = CornerQuad(points[0], points[1], points[2], points[3])
        cases.append(
            {
                "op": "cosine_angle",
                "p1": _point_json(*second),
                "p2": _point_json(*third),
                "p0": _point_json(*first),
                "expected": cosine_angle(
                    LayoutPoint(*second), LayoutPoint(*third), LayoutPoint(*first)
                ),
            }
        )
        cases.append(
            {
                "op": "is_rectangle",
                "corners": [
                    _point_json(*point) for point in (first, second, third, fourth)
                ],
                "expected": is_rectangle(corners),
            }
        )
        found = order_corner_indices(points)
        cases.append(
            {
                "op": "order_corner_indices",
                "points": [_point_json(*point) for point in quad],
                "expected": [
                    found.top_left,
                    found.top_right,
                    found.bottom_right,
                    found.bottom_left,
                ],
            }
        )
    return cases


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(case, sort_keys=True) for case in _cases()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
