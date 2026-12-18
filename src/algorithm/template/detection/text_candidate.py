# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# The result every text-reading library adapter returns, so OCR and barcode share one shape.
# Confidence is on a 0-1 scale; an adapter without a score reports 1.0 for a successful read.
from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - annotation only; python2ts emits no runtime import
from dataclasses import dataclass

from src.utils.checked_access import require_index


@dataclass(frozen=True)
class TextCandidate:
    text: str
    box: Sequence[Sequence[float]]
    polygon: Sequence[Sequence[float]]
    confidence: float


def confidence_of(candidate: TextCandidate) -> float:
    return candidate.confidence


def filter_candidates(
    candidates: list[TextCandidate], confidence_threshold: float
) -> list[TextCandidate]:
    return [
        candidate
        for candidate in candidates
        if candidate.confidence >= confidence_threshold
    ]


def sort_candidates(candidates: list[TextCandidate]) -> list[TextCandidate]:
    return sorted(candidates, key=confidence_of, reverse=True)


def best_candidate(
    candidates: list[TextCandidate], confidence_threshold: float
) -> TextCandidate | None:
    # The best read is dropped when its confidence equals the threshold (an OCR quirk, kept for parity).
    ranked = sort_candidates(filter_candidates(candidates, confidence_threshold))
    if len(ranked) == 0:
        return None
    top = require_index(ranked, 0)
    if top.confidence <= confidence_threshold:
        return None
    return top
