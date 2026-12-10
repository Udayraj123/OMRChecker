# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""CPython reference results for the TS runtime helpers (ts/src/runtime/py_runtime.ts).

The fixture is checked in; ts/src/runtime/py_runtime.test.ts replays it. Regenerate with:
    uv run python -c "from src.tests.port.test_runtime_cases import write_fixture; write_fixture()"
"""

from __future__ import annotations

import json
import math
import random
import statistics
from typing import TYPE_CHECKING

from src.tests.port.test_ts_port import TS_ROOT

if TYPE_CHECKING:
    from pathlib import Path

FIXTURE = TS_ROOT / "fixtures" / "runtime_cases.jsonl"
SEED = 20261202


def _random_floats(rng: random.Random, count: int) -> list[float]:
    return [rng.uniform(-1e6, 1e6) * 10 ** rng.randint(-8, 8) for _ in range(count)]


def _fsum_cases(rng: random.Random) -> list[dict[str, object]]:
    hard = [
        [0.1] * 10,
        [1e100, 1.0, -1e100],
        [1e16, 1.0, 1.0],
        [3.0, 1e-16, 1e-16, 1e-16],
        [2.0**-1074, 2.0**-1074],
    ]
    cases = [{"op": "fsum", "values": values} for values in hard]
    for _ in range(300):
        values = _random_floats(rng, rng.randint(0, 25))
        cases.append({"op": "fsum", "values": values})
    return [{**case, "expected": math.fsum(case["values"])} for case in cases]


# The builtin sum() of float marks (production scoring, question_scoring.sheet_total). CPython 3.12+
# compensates float sums, so plain addition gives 0.9999999999999999 for ten 0.1s. Finite values only:
# JSON cannot carry inf or nan.
SUM_EDGES = [
    [],
    [0.1] * 10,
    [1e16, 1.0, -1e16],
    [1e100, 1.0, -1e100],
    [3.0, 1e-16, 1e-16, 1e-16],
    [-0.6666666666666666, 2.0, -0.6666666666666666, 0.1, 0.2],
]
MARK_VALUES = [2.0, -2.0 / 3, 0.1, -0.1, 0.25, 0.0, 1.5, -0.3]


def _sum_cases(rng: random.Random) -> list[dict[str, object]]:
    values_list = [*SUM_EDGES]
    values_list.extend(
        [rng.choice(MARK_VALUES) for _ in range(rng.randint(0, 30))] for _ in range(300)
    )
    return [
        {"op": "sum", "values": values, "expected": sum(values)}
        for values in values_list
    ]


def _fmean_cases(rng: random.Random) -> list[dict[str, object]]:
    cases = []
    for _ in range(200):
        values = _random_floats(rng, rng.randint(1, 25))
        cases.append(
            {"op": "fmean", "values": values, "expected": statistics.fmean(values)}
        )
    return cases


# Quotients that round up to an integer in floating point: CPython gives 9.0 for 1 // 0.1.
FLOOR_DIV_EDGES = [
    (1.0, 0.1),
    (3.0, 0.1),
    (-1.0, 0.1),
    (0.3, 0.1),
    (1.0, 0.2),
    (2.1, 0.7),
    (-2.1, 0.7),
    (7.0, -0.1),
]


def _floor_div_cases(rng: random.Random) -> list[dict[str, object]]:
    divisors = [2.0, -2.0, 0.5, 3.7, -3.7, 1.0, 7.0, 0.1, -0.1, 0.2, 0.7]
    cases = []
    for _ in range(300):
        dividend = rng.uniform(-1000.0, 1000.0)
        divisor = rng.choice(divisors)
        cases.append(
            {
                "op": "floorDiv",
                "dividend": dividend,
                "divisor": divisor,
                "expected": dividend // divisor,
            }
        )
    cases.extend(
        {
            "op": "floorDiv",
            "dividend": dividend,
            "divisor": divisor,
            "expected": dividend // divisor,
        }
        for dividend, divisor in FLOOR_DIV_EDGES
    )
    return cases


def _range_cases() -> list[dict[str, object]]:
    return [
        {
            "op": "range",
            "start": start,
            "stop": stop,
            "expected": list(range(start, stop)),
        }
        for start, stop in [(0, 0), (0, 5), (2, 7), (5, 2), (-3, 2)]
    ] + [
        {"op": "range1", "stop": stop, "expected": list(range(stop))}
        for stop in [0, 1, 4, -2]
    ]


def _slice_cases(rng: random.Random) -> list[dict[str, object]]:
    items = [10, 11, 12, 13, 14, 15]
    bounds: list[int | None] = [None, -9, -6, -2, 0, 2, 6, 9]
    cases: list[dict[str, object]] = [
        {
            "op": "slice",
            "items": items,
            "start": start,
            "stop": stop,
            "expected": items[start:stop],
        }
        for start in bounds
        for stop in bounds
    ]
    rng.shuffle(cases)
    return cases


def _extreme_cases(rng: random.Random) -> list[dict[str, object]]:
    cases = []
    for _ in range(100):
        values = _random_floats(rng, rng.randint(1, 12))
        cases.append({"op": "max", "values": values, "expected": max(values)})
        cases.append({"op": "min", "values": values, "expected": min(values)})
    cases.append({"op": "max", "values": [1, 3, 3], "expected": 3})
    cases.append({"op": "max2", "a": 0, "b": -4.5, "expected": 0})
    return cases


def _keyed_cases(rng: random.Random) -> list[dict[str, object]]:
    cases = []
    for _ in range(150):
        items = [
            {"id": index, "k": float(rng.randint(0, 4))}
            for index in range(rng.randint(1, 10))
        ]
        cases.append(
            {
                "op": "max_key",
                "items": items,
                "expected": max(items, key=lambda item: item["k"])["id"],
            }
        )
        cases.append(
            {
                "op": "min_key",
                "items": items,
                "expected": min(items, key=lambda item: item["k"])["id"],
            }
        )
        cases.append(
            {
                "op": "sorted_key",
                "items": items,
                "expected": [
                    item["id"] for item in sorted(items, key=lambda i: i["k"])
                ],
            }
        )
    return cases


def _zip_cases(rng: random.Random) -> list[dict[str, object]]:
    cases = []
    for _ in range(50):
        first = list(range(rng.randint(0, 6)))
        second = list(range(rng.randint(0, 6)))
        cases.append(
            {
                "op": "zip",
                "first": first,
                "second": second,
                "expected": [list(pair) for pair in zip(first, second, strict=False)],
            }
        )
    return cases


ROUND_EDGES = [0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.4, -0.4, 2.675, 1e15 + 0.5]


def _round_cases(rng: random.Random) -> list[dict[str, object]]:
    values = [*ROUND_EDGES, *(rng.uniform(-1e4, 1e4) for _ in range(200))]
    return [
        {"op": "round", "value": value, "expected": round(value)} for value in values
    ]


def _encode(case: dict[str, object]) -> str:
    return json.dumps(case, sort_keys=True, separators=(",", ":"))


def build_cases() -> list[dict[str, object]]:
    rng = random.Random(SEED)  # noqa: S311
    return [
        *_fsum_cases(rng),
        *_sum_cases(rng),
        *_fmean_cases(rng),
        *_floor_div_cases(rng),
        *_range_cases(),
        *_slice_cases(rng),
        *_extreme_cases(rng),
        *_keyed_cases(rng),
        *_zip_cases(rng),
        *_round_cases(rng),
    ]


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_encode(case) for case in build_cases()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_runtime_fixture_matches_cpython() -> None:
    expected = [_encode(case) for case in build_cases()]
    actual = FIXTURE.read_text(encoding="utf-8").splitlines()
    assert actual == expected, (
        "ts/fixtures/runtime_cases.jsonl is stale; see module docstring"
    )
