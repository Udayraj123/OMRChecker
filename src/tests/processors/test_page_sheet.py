# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.processors.page_sheet import (
    PageCandidate,
    default_page_sheet_rules,
    select_page_candidate,
)
from src.utils.corner_adapters import corners_from_lists

SQUARE = corners_from_lists([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
SKEWED = corners_from_lists([[0.0, 0.0], [100.0, 0.0], [200.0, 100.0], [0.0, 100.0]])


def test_default_rules_match_v2_page_floor() -> None:
    rules = default_page_sheet_rules()
    assert rules.min_area == 8000
    assert rules.candidate_count == 5


def test_no_candidates_selects_nothing() -> None:
    assert select_page_candidate([], default_page_sheet_rules()) is None


def test_selects_first_rectangle_at_or_above_min_area() -> None:
    candidates = [
        PageCandidate(area=9000.0, quad=SKEWED),
        PageCandidate(area=8500.0, quad=SQUARE),
        PageCandidate(area=8000.0, quad=SQUARE),
    ]
    assert select_page_candidate(candidates, default_page_sheet_rules()) == 1


def test_skips_candidates_below_min_area() -> None:
    candidates = [PageCandidate(area=7999.0, quad=SQUARE)]
    assert select_page_candidate(candidates, default_page_sheet_rules()) is None


def test_skips_candidates_without_four_corners() -> None:
    candidates = [PageCandidate(area=9000.0, quad=None)]
    assert select_page_candidate(candidates, default_page_sheet_rules()) is None


def test_skips_quadrilaterals_that_are_not_rectangles() -> None:
    candidates = [PageCandidate(area=9000.0, quad=SKEWED)]
    assert select_page_candidate(candidates, default_page_sheet_rules()) is None
