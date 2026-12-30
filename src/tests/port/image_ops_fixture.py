# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Writes CPython results for the portable image operations; the TS replay checks them.

Each line is one case of a family: gamma tables, zone clipping, resize sizes, pad ranges,
point-to-segment distance, nearest edge, and the contour split on patch corners.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.utils import image_ops
from src.utils.image_ops import EdgeSegment

FIXTURE = (
    Path(__file__).resolve().parents[3] / "ts" / "fixtures" / "image_ops_cases.jsonl"
)
RANDOM_SEED = 20261207
CASE_COUNT = 120
GAMMAS = [0.4, 0.5, 1.0, 1.8, 2.2]


def _point_json(point: LayoutPoint) -> dict[str, float]:
    return {"x": point.x, "y": point.y}


def _random_point(rng: random.Random, limit: int) -> LayoutPoint:
    return LayoutPoint(float(rng.randint(0, limit)), float(rng.randint(0, limit)))


def _gamma_cases() -> list[dict[str, object]]:
    return [
        {
            "family": "gamma",
            "gamma": gamma,
            "expected": image_ops.gamma_lookup_table(gamma),
        }
        for gamma in GAMMAS
    ]


def _clip_cases(rng: random.Random) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for _ in range(CASE_COUNT):
        start = _random_point(rng, 120)
        end = _random_point(rng, 120)
        width, height = rng.randint(1, 90), rng.randint(1, 90)
        expected = image_ops.clip_zone_to_bounds(start, end, width, height)
        cases.append(
            {
                "family": "clip",
                "start": _point_json(start),
                "end": _point_json(end),
                "width": width,
                "height": height,
                "expected": expected,
            }
        )
    return cases


def _resize_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for image_height, image_width, target_width, target_height in [
        (300, 200, 100, None),
        (300, 200, None, 150),
        (300, 200, 100, 90),
        (7, 13, 26, None),
        (9, 4, None, 3),
    ]:
        size = image_ops.resize_target_size(
            image_height, image_width, target_width, target_height
        )
        cases.append(
            {
                "family": "resize",
                "imageHeight": image_height,
                "imageWidth": image_width,
                "targetWidth": target_width,
                "targetHeight": target_height,
                "expected": [size.width, size.height],
            }
        )
    return cases


def _pad_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for input_height, input_width, padding_width, padding_height in [
        (10, 20, 5, 3),
        (1, 1, 0, 0),
        (480, 640, 120, 60),
    ]:
        border = image_ops.pad_range_from_center(
            input_height, input_width, padding_width, padding_height
        )
        cases.append(
            {
                "family": "pad",
                "inputHeight": input_height,
                "inputWidth": input_width,
                "paddingWidth": padding_width,
                "paddingHeight": padding_height,
                "expected": [border.top, border.bottom, border.left, border.right],
            }
        )
    return cases


def _distance_cases(rng: random.Random) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for _ in range(CASE_COUNT):
        point = _random_point(rng, 200)
        start = _random_point(rng, 200)
        end = _random_point(rng, 200)
        if start == end:
            continue
        expected = image_ops.point_segment_distance(point, start, end)
        cases.append(
            {
                "family": "distance",
                "point": _point_json(point),
                "start": _point_json(start),
                "end": _point_json(end),
                "expected": expected,
            }
        )
    return cases


def _random_quad(rng: random.Random) -> list[LayoutPoint]:
    left, top = rng.randint(0, 40), rng.randint(0, 40)
    width, height = rng.randint(60, 160), rng.randint(60, 160)
    return [
        LayoutPoint(float(left + rng.randint(0, 6)), float(top + rng.randint(0, 6))),
        LayoutPoint(
            float(left + width + rng.randint(0, 6)), float(top + rng.randint(0, 6))
        ),
        LayoutPoint(
            float(left + width + rng.randint(0, 6)),
            float(top + height + rng.randint(0, 6)),
        ),
        LayoutPoint(
            float(left + rng.randint(0, 6)), float(top + height + rng.randint(0, 6))
        ),
    ]


def _split_cases(rng: random.Random) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for _ in range(40):
        corners = _random_quad(rng)
        contour = [_random_point(rng, 240) for _ in range(rng.randint(4, 60))]
        split = image_ops.split_contour_on_corners(corners, contour)
        cases.append(
            {
                "family": "split",
                "corners": [_point_json(point) for point in corners],
                "contour": [_point_json(point) for point in contour],
                "expected": {
                    "corners": [_point_json(point) for point in split.corners],
                    "TOP": [_point_json(point) for point in split.top],
                    "RIGHT": [_point_json(point) for point in split.right],
                    "BOTTOM": [_point_json(point) for point in split.bottom],
                    "LEFT": [_point_json(point) for point in split.left],
                    "nearest": [
                        {"distance": found.distance, "edgeType": found.edge_type}
                        for found in split.nearest_edges
                    ],
                },
            }
        )
    return cases


def _nearest_cases(rng: random.Random) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    quad = _random_quad(rng)
    edges = [
        EdgeSegment(quad[0], quad[1]),
        EdgeSegment(quad[1], quad[2]),
        EdgeSegment(quad[2], quad[3]),
        EdgeSegment(quad[3], quad[0]),
    ]
    for _ in range(CASE_COUNT):
        point = _random_point(rng, 240)
        found = image_ops.nearest_edge(point, edges)
        cases.append(
            {
                "family": "nearest",
                "point": _point_json(point),
                "edges": [
                    [_point_json(edge.start), _point_json(edge.end)] for edge in edges
                ],
                "expected": {"distance": found.distance, "edgeType": found.edge_type},
            }
        )
    return cases


def build_cases() -> list[dict[str, object]]:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible fixture data
    return [
        *_gamma_cases(),
        *_clip_cases(rng),
        *_resize_cases(),
        *_pad_cases(),
        *_distance_cases(rng),
        *_nearest_cases(rng),
        *_split_cases(rng),
    ]


def write_fixture() -> Path:
    lines = [json.dumps(case, sort_keys=True) for case in build_cases()]
    FIXTURE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return FIXTURE
