# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Single-number bubble confidence from means / gaps (gray vs black distinction).

Replaces relying on the ``show_confidence_metrics`` doubt dump for factory /
run-event signals. Open for new scorers via ``BubbleConfidenceScorer`` (OCP);
emit adapters depend on the protocol, not a concrete formula (DIP).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from src.schemas.defaults.config import CONFIG_DEFAULTS


@dataclass(frozen=True)
class ThresholdingConfidenceParams:
    """Subset of ``config.thresholding`` used for gray/black separation scoring."""

    min_jump: float
    confident_surplus: float
    global_threshold_margin: float

    @classmethod
    def from_tuning(
        cls, thresholding: object | None = None
    ) -> ThresholdingConfidenceParams:
        defaults = CONFIG_DEFAULTS.thresholding
        source = thresholding if thresholding is not None else defaults

        def _num(name: str, fallback: float) -> float:
            raw = getattr(source, name, None)
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(source, dict):
                value = source.get(name)
                if isinstance(value, (int, float)):
                    return float(value)
            return fallback

        return cls(
            min_jump=_num("MIN_JUMP", float(defaults.MIN_JUMP)),
            confident_surplus=_num(
                "CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY",
                float(defaults.CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY),
            ),
            global_threshold_margin=_num(
                "GLOBAL_THRESHOLD_MARGIN",
                float(defaults.GLOBAL_THRESHOLD_MARGIN),
            ),
        )


@dataclass(frozen=True)
class BubbleMarkClarity:
    """Per-bubble clarity: how far the mean sits from the gray/black split."""

    mean_value: float
    side: str  # "marked" (darker) | "unmarked" (lighter)
    clarity: float  # 0-1


@dataclass(frozen=True)
class FieldConfidenceReport:
    """Field-level score plus per-bubble breakdown (ISP: consumers take what they need)."""

    confidence: float
    max_jump: float
    split_mean: float | None
    bubbles: tuple[BubbleMarkClarity, ...]

    @property
    def min_bubble_clarity(self) -> float:
        if not self.bubbles:
            return self.confidence
        return min(bubble.clarity for bubble in self.bubbles)


class BubbleConfidenceScorer(Protocol):
    """Strategy for turning bubble means into a 0-1 confidence report."""

    def score_field(
        self,
        mean_values: list[float],
        params: ThresholdingConfidenceParams,
    ) -> FieldConfidenceReport: ...

    def score_sheet(self, field_confidences: list[float]) -> float: ...


class GapSeparationConfidenceScorer:
    """Confidence from the largest mean gap and distance of each bubble to that split.

    Darker means are treated as marked (blacker fill); lighter as unmarked (gray
    paper). A large gap relative to ``MIN_JUMP`` plus surplus, and bubbles sitting
    well away from the split (vs ``GLOBAL_THRESHOLD_MARGIN``), raise confidence.
    """

    def score_field(
        self,
        mean_values: list[float],
        params: ThresholdingConfidenceParams,
    ) -> FieldConfidenceReport:
        values = [float(value) for value in mean_values]
        if not values:
            return FieldConfidenceReport(0.0, 0.0, None, ())
        if len(values) == 1:
            return FieldConfidenceReport(
                1.0,
                0.0,
                values[0],
                (BubbleMarkClarity(values[0], "unmarked", 1.0),),
            )

        ordered = sorted(values)
        gap_index = 0
        max_jump = ordered[1] - ordered[0]
        for index in range(1, len(ordered) - 1):
            jump = ordered[index + 1] - ordered[index]
            if jump > max_jump:
                max_jump = jump
                gap_index = index

        # Split sits in the middle of the largest unmarked/marked gap.
        split_mean = (ordered[gap_index] + ordered[gap_index + 1]) / 2.0
        denom = params.min_jump + params.confident_surplus
        gap_strength = 1.0 if denom <= 0 else min(1.0, max(0.0, max_jump / denom))
        margin = max(params.global_threshold_margin, max_jump / 2.0, 1.0)

        bubbles: list[BubbleMarkClarity] = []
        for mean in values:
            side = "marked" if mean < split_mean else "unmarked"
            clarity = min(1.0, abs(mean - split_mean) / margin)
            bubbles.append(BubbleMarkClarity(mean, side, round(clarity, 4)))

        mean_clarity = sum(bubble.clarity for bubble in bubbles) / len(bubbles)
        # Equal weight: separation quality and how cleanly each bubble sits.
        confidence = round(0.5 * gap_strength + 0.5 * mean_clarity, 4)
        return FieldConfidenceReport(
            confidence,
            round(max_jump, 4),
            round(split_mean, 4),
            tuple(bubbles),
        )

    def score_sheet(self, field_confidences: list[float]) -> float:
        if not field_confidences:
            return 0.0
        return round(
            sum(float(value) for value in field_confidences) / len(field_confidences),
            4,
        )


DEFAULT_BUBBLE_CONFIDENCE_SCORER: BubbleConfidenceScorer = (
    GapSeparationConfidenceScorer()
)


def bubble_field_confidence_report(
    mean_values: list[float],
    *,
    params: ThresholdingConfidenceParams | None = None,
    scorer: BubbleConfidenceScorer | None = None,
) -> FieldConfidenceReport:
    """Field report using the default gap-separation scorer unless injected."""
    active = scorer or DEFAULT_BUBBLE_CONFIDENCE_SCORER
    return active.score_field(
        mean_values,
        params or ThresholdingConfidenceParams.from_tuning(),
    )


def bubble_field_confidence_score(
    mean_values: list[float],
    *,
    min_jump: float | None = None,
    confident_surplus: float | None = None,
    global_threshold_margin: float | None = None,
    scorer: BubbleConfidenceScorer | None = None,
) -> float:
    """Back-compat scalar: field ``confidence`` only."""
    base = ThresholdingConfidenceParams.from_tuning()
    params = ThresholdingConfidenceParams(
        min_jump=float(min_jump) if min_jump is not None else base.min_jump,
        confident_surplus=(
            float(confident_surplus)
            if confident_surplus is not None
            else base.confident_surplus
        ),
        global_threshold_margin=(
            float(global_threshold_margin)
            if global_threshold_margin is not None
            else base.global_threshold_margin
        ),
    )
    return bubble_field_confidence_report(
        mean_values, params=params, scorer=scorer
    ).confidence


def bubble_sheet_confidence_score(
    field_mean_lists: list[list[float]],
    *,
    params: ThresholdingConfidenceParams | None = None,
    scorer: BubbleConfidenceScorer | None = None,
) -> float:
    """Combined sheet confidence: mean of per-field scores."""
    active = scorer or DEFAULT_BUBBLE_CONFIDENCE_SCORER
    resolved = params or ThresholdingConfidenceParams.from_tuning()
    field_scores = [
        active.score_field(means, resolved).confidence for means in field_mean_lists
    ]
    return active.score_sheet(field_scores)
