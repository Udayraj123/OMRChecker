# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure page-sheet selection for CropPage. No cv2 here, so python2ts can translate it
# (see AGENTS.md, Python to TypeScript porting).

from dataclasses import dataclass

from src.algorithm.template.layout.layout_geometry import CornerQuad  # noqa: TC001
from src.utils.corner_geometry import is_rectangle


@dataclass(frozen=True)
class PageSheetRules:
    # Approved v2 floor, lower than v1's 80000; see AGENTS.md Last verification.
    min_area: float = 8000
    candidate_count: int = 5


@dataclass(frozen=True)
class PageCandidate:
    area: float
    # None unless the contour approximates to four corners. Kept on one line with
    # fmt: skip because python2ts cannot parse a wrapped union annotation.
    quad: CornerQuad | None


def default_page_sheet_rules() -> PageSheetRules:
    return PageSheetRules()


def select_page_candidate(
    candidates: list[PageCandidate], rules: PageSheetRules
) -> int | None:
    # Candidates arrive largest first; the first rectangle above the floor is the page.
    for index, candidate in enumerate(candidates):
        if candidate.area < rules.min_area:
            continue
        if candidate.quad is not None and is_rectangle(candidate.quad):
            return index
    return None
