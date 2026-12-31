# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate: auto_contrast_stretch must equal the original tutorial algorithm, and the committed
# TS fixture must equal the Python results. Regenerate with:
# OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_contrast_stretch_fixture.py

import json
import os
import random
from pathlib import Path

from src.processors.contrast_stretch import auto_contrast_stretch

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "contrast_stretch_cases.json"
)


def _original_stretch(
    hist: list[float], clip_hist_percent: float
) -> tuple[bool, float, float]:
    """The pre-port algorithm, kept as the reference for parity."""
    hist_size = len(hist)
    accumulator = [float(hist[0])]
    for index in range(1, hist_size):
        accumulator.append(accumulator[index - 1] + float(hist[index]))
    maximum = accumulator[-1]
    clip_hist_percent *= maximum / 100.0
    clip_hist_percent /= 2.0
    minimum_gray = 0
    while (
        minimum_gray < hist_size - 1 and accumulator[minimum_gray] < clip_hist_percent
    ):
        minimum_gray += 1
    maximum_gray = hist_size - 1
    while maximum_gray > 0 and accumulator[maximum_gray] >= (
        maximum - clip_hist_percent
    ):
        maximum_gray -= 1
    if maximum_gray <= minimum_gray:
        return True, 1.0, 0.0
    alpha = 255 / (maximum_gray - minimum_gray)
    return False, alpha, -minimum_gray * alpha


def _build_cases() -> list[tuple[list[float], float]]:
    rng = random.Random(20261207)  # noqa: S311 - reproducible fixture data, not security
    cases: list[tuple[list[float], float]] = []
    cases.append(([0.0] * 256, 1))
    cases.append(([5.0] + [0.0] * 255, 1))
    cases.append(([0.0] * 128 + [7.0] + [0.0] * 127, 0))
    for _ in range(40):
        hist = [float(rng.randint(0, 50)) for _ in range(256)]
        cases.append((hist, rng.choice([0, 1, 2.5, 10])))
    for _ in range(20):
        # Photo-like histograms: a dark ink band and a bright paper peak.
        hist = [float(rng.randint(0, 3)) for _ in range(256)]
        for index in range(rng.randint(20, 60), rng.randint(60, 120)):
            hist[index] += float(rng.randint(10, 400))
        for index in range(rng.randint(180, 220), 256):
            hist[index] += float(rng.randint(50, 900))
        cases.append((hist, rng.choice([1, 2, 5])))
    return cases


def _expected() -> list[dict]:
    expected = []
    for histogram, clip in _build_cases():
        stretch = auto_contrast_stretch(histogram, clip)
        identity, alpha, beta = _original_stretch(histogram, clip)
        assert stretch.is_identity == identity
        assert stretch.alpha == alpha
        assert stretch.beta == beta
        expected.append(
            {
                "histogram": histogram,
                "clip": clip,
                "alpha": stretch.alpha,
                "beta": stretch.beta,
                "isIdentity": stretch.is_identity,
            }
        )
    return expected


def test_fixture_matches_python_and_original_algorithm() -> None:
    expected = _expected()
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(expected) + "\n", encoding="utf-8")
    actual = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert actual == expected
