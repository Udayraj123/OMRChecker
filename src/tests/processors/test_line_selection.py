# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import pytest

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.processors.internal.line_selection import (
    select_line_points,
    selected_edge_for_line,
    target_edge_for_line,
)

CONTOUR = [LayoutPoint(0, 0), LayoutPoint(20, 0), LayoutPoint(40, 0)]
LINE_START = LayoutPoint(0, 10)
LINE_END = LayoutPoint(40, 10)


def _xy(points: list[LayoutPoint]) -> list[tuple[float, float]]:
    return [(p.x, p.y) for p in points]


def test_selected_edge_equal_to_target_keeps_the_order() -> None:
    found = select_line_points(CONTOUR, "TOP", "TOP", LINE_START, LINE_END, 3)
    assert _xy(found.control_points) == [(0, 0), (20, 0), (40, 0)]
    assert _xy(found.destination_points) == [(0, 10), (20, 10), (40, 10)]
    assert _xy(found.selected_contour) == [(0, 0), (20, 0), (40, 0)]


def test_selected_edge_other_than_target_reverses_contour_and_line() -> None:
    found = select_line_points(CONTOUR, "TOP", "BOTTOM", LINE_START, LINE_END, 3)
    assert _xy(found.control_points) == [(40, 0), (20, 0), (0, 0)]
    assert _xy(found.destination_points) == [(40, 10), (20, 10), (0, 10)]


def test_budget_below_two_is_refused() -> None:
    with pytest.raises(ValueError, match="max_points=1 < 2"):
        select_line_points(CONTOUR, "TOP", "TOP", LINE_START, LINE_END, 1)


@pytest.mark.parametrize(
    ("zone_preset", "selector", "expected_edge"),
    [
        ("topLine", "LINE_INNER_EDGE", "BOTTOM"),
        ("topLine", "LINE_OUTER_EDGE", "TOP"),
        ("leftLine", "LINE_INNER_EDGE", "RIGHT"),
        ("leftLine", "LINE_OUTER_EDGE", "LEFT"),
        ("bottomLine", "LINE_INNER_EDGE", "TOP"),
        ("bottomLine", "LINE_OUTER_EDGE", "BOTTOM"),
        ("rightLine", "LINE_INNER_EDGE", "LEFT"),
        ("rightLine", "LINE_OUTER_EDGE", "RIGHT"),
    ],
)
def test_selected_edge_for_line_follows_the_selector(
    zone_preset: str, selector: str, expected_edge: str
) -> None:
    assert selected_edge_for_line(zone_preset, selector) == expected_edge


@pytest.mark.parametrize(
    ("zone_preset", "expected_edge"),
    [
        ("topLine", "TOP"),
        ("rightLine", "RIGHT"),
        ("bottomLine", "BOTTOM"),
        ("leftLine", "LEFT"),
    ],
)
def test_target_edge_for_line_is_the_zone_edge(
    zone_preset: str, expected_edge: str
) -> None:
    assert target_edge_for_line(zone_preset) == expected_edge


def test_unknown_selector_is_refused() -> None:
    with pytest.raises(ValueError, match="LINE_MIDDLE"):
        selected_edge_for_line("leftLine", "LINE_MIDDLE")
