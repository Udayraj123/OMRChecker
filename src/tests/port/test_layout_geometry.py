# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Layout geometry: unit behavior plus the synthetic replay fixture.

ts/fixtures/geometry_cases.jsonl is generated from this module and replayed by the TS gate.
Regenerate with:
    uv run python -c "from src.tests.port.test_layout_geometry import write_fixture; write_fixture()"
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
    compute_bounding_box_extent,
    compute_bounding_box_origin,
    compute_bubble_origins,
    compute_field_origins,
    compute_scan_box_origin,
    compute_shifted_position,
)
from src.tests.port.test_ts_port import TS_ROOT

if TYPE_CHECKING:
    from pathlib import Path

FIXTURE = TS_ROOT / "fixtures" / "geometry_cases.jsonl"
DIRECTIONS = ("vertical", "horizontal")
ORIGINS = (LayoutPoint(0, 0), LayoutPoint(10.5, -4), LayoutPoint(3.0, 7.25))
GAPS = (0, 2.5, -1)
COUNTS = (0, 1, 3)
BOX_SETS = (
    [LayoutPoint(1.0, 2.0)],
    [LayoutPoint(0.0, 5.0), LayoutPoint(4.5, 1.0)],
    [LayoutPoint(2.0, 2.0), LayoutPoint(-3.0, 8.0), LayoutPoint(6.0, 0.5)],
)
ROUNDING_ORIGINS = (
    LayoutPoint(2.5, -0.5),
    LayoutPoint(-1.5, 0.49),
    LayoutPoint(7.51, -3.5),
)
SHIFTS = (LayoutPoint(0, 0), LayoutPoint(-2.5, 3), LayoutPoint(1, -0.25))
FAR_CORNER_SETS = (
    [LayoutPoint(2.0, 4.0)],
    [LayoutPoint(3.0, 6.5), LayoutPoint(6.5, 3.0)],
    [LayoutPoint(3.0, 3.0), LayoutPoint(1.0, 11.0), LayoutPoint(8.5, 3.5)],
)


def as_json(value: Any) -> Any:  # noqa: ANN401
    if isinstance(value, LayoutPoint):
        return asdict(value)
    if isinstance(value, list):
        return [as_json(item) for item in value]
    return value


def build_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for origin, direction, gap, count in itertools.product(
        ORIGINS, DIRECTIONS, GAPS, COUNTS
    ):
        args = [origin, direction, gap, count]
        cases.append(
            {
                "function": "compute_field_origins",
                "args": as_json(args),
                "result": as_json(compute_field_origins(*args)),
            }
        )
        cases.append(
            {
                "function": "compute_bubble_origins",
                "args": as_json(args),
                "result": as_json(compute_bubble_origins(*args)),
            }
        )
    cases.extend(
        {
            "function": "compute_scan_box_origin",
            "args": as_json([origin]),
            "result": as_json(compute_scan_box_origin(origin)),
        }
        for origin in (*ORIGINS, *ROUNDING_ORIGINS)
    )
    for position, shift in itertools.product(ORIGINS, SHIFTS):
        cases.append(
            {
                "function": "compute_shifted_position",
                "args": as_json([position, shift]),
                "result": as_json(compute_shifted_position(position, shift)),
            }
        )
    for index in range(len(BOX_SETS)):
        boxes = BOX_SETS[index]
        far_corners = FAR_CORNER_SETS[index]
        cases.append(
            {
                "function": "compute_bounding_box_origin",
                "args": [as_json(boxes)],
                "result": as_json(compute_bounding_box_origin(boxes)),
            }
        )
        cases.append(
            {
                "function": "compute_bounding_box_extent",
                "args": [as_json(boxes), as_json(far_corners)],
                "result": as_json(compute_bounding_box_extent(boxes, far_corners)),
            }
        )
    return cases


def _line(case: dict[str, Any]) -> str:
    return json.dumps(case, sort_keys=True, separators=(",", ":"))


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(sorted({_line(c) for c in build_cases()})) + "\n", encoding="utf-8"
    )


def test_vertical_fields_step_along_x_and_bubbles_along_y() -> None:
    fields = compute_field_origins(LayoutPoint(0, 0), "vertical", 10, 3)
    bubbles = compute_bubble_origins(LayoutPoint(0, 0), "vertical", 5, 3)
    assert fields == [
        LayoutPoint(0.0, 0.0),
        LayoutPoint(10.0, 0.0),
        LayoutPoint(20.0, 0.0),
    ]
    assert bubbles == [LayoutPoint(0, 0), LayoutPoint(0, 5), LayoutPoint(0, 10)]


def test_horizontal_fields_step_along_y_and_bubbles_along_x() -> None:
    fields = compute_field_origins(LayoutPoint(0, 0), "horizontal", 10, 2)
    bubbles = compute_bubble_origins(LayoutPoint(0, 0), "horizontal", 5, 2)
    assert fields == [LayoutPoint(0.0, 0.0), LayoutPoint(0.0, 10.0)]
    assert bubbles == [LayoutPoint(0, 0), LayoutPoint(5, 0)]


def test_bounding_box_extent_spans_the_far_corners() -> None:
    origins = [LayoutPoint(0.0, 5.0), LayoutPoint(4.5, 1.0)]
    far_corners = [LayoutPoint(3.0, 6.5), LayoutPoint(6.5, 3.0)]
    assert compute_bounding_box_origin(origins) == LayoutPoint(0.0, 1.0)
    assert compute_bounding_box_extent(origins, far_corners) == LayoutPoint(6.5, 5.5)


def test_shifted_position_adds_shift_to_position() -> None:
    assert compute_shifted_position(LayoutPoint(4, 5), LayoutPoint(-1, 2.5)) == (
        LayoutPoint(3, 7.5)
    )


def test_fixture_matches_module() -> None:
    expected = {_line(case) for case in build_cases()}
    actual = set(FIXTURE.read_text(encoding="utf-8").splitlines())
    assert actual == expected, (
        "ts/fixtures/geometry_cases.jsonl is stale; see module docstring"
    )
