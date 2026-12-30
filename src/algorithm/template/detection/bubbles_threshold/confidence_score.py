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
    def create_from_tuning(
        cls, thresholding: object | None = None
    ) -> ThresholdingConfidenceParams:
        defaults = CONFIG_DEFAULTS.thresholding
        source = thresholding if thresholding is not None else defaults

        def _read_float_setting(name: str, fallback: float) -> float:
            raw = getattr(source, name, None)
            if isinstance(raw, (int, float)):
                return float(raw)
            if isinstance(source, dict):
                value = source.get(name)
                if isinstance(value, (int, float)):
                    return float(value)
            return fallback

        return cls(
            min_jump=_read_float_setting("MIN_JUMP", float(defaults.MIN_JUMP)),
            confident_surplus=_read_float_setting(
                "CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY",
                float(defaults.CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY),
            ),
            global_threshold_margin=_read_float_setting(
                "GLOBAL_THRESHOLD_MARGIN",
                float(defaults.GLOBAL_THRESHOLD_MARGIN),
            ),
        )


@dataclass(frozen=True)
class BubbleMarkClarity:
    """Per-bubble clarity: how far the mean sits from the gray/black split."""

    mean_value: float
    mark_state: str  # "marked" (darker) | "unmarked" (lighter)
    threshold_clarity: float  # 0-1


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
        return min(bubble.threshold_clarity for bubble in self.bubbles)


# A bubble this close to half-filled is ambiguous even when it clears the distance band,
# but only when it also sits within this many margins of the threshold.
FILL_GRAYNESS_CUTOFF = 0.9
FILL_GRAYNESS_REACH_MARGINS = 3.0
_MAX_GRAY_LEVEL = 255.0


@dataclass(frozen=True)
class BubbleConfusion:
    """Where a bubble mean sits relative to the threshold actually used to decide it."""

    mark_state: str  # "marked" (darker than threshold) | "unmarked"
    threshold_clarity: float  # 0-1: distance to threshold over the margin, capped at 1
    fill_grayness: float  # 0-1: 1 at half fill, 0 when fully dark or fully light
    in_confusion_zone: bool  # near the threshold, or gray and not far from it


def confusion_margin(params: ThresholdingConfidenceParams) -> float:
    """Half-width of the confusion band around the decision threshold."""
    return max(params.global_threshold_margin, 1.0)


def fill_grayness(mean_value: float) -> float:
    """How close a bubble is to half filled (``fill = (255 - mean) / 255``)."""
    fill = min(1.0, max(0.0, (_MAX_GRAY_LEVEL - float(mean_value)) / _MAX_GRAY_LEVEL))
    return round(1.0 - abs(2.0 * fill - 1.0), 4)


def bubble_confusion(
    mean_value: float,
    decision_threshold: float,
    params: ThresholdingConfidenceParams,
) -> BubbleConfusion:
    """Classify one bubble against the decision threshold (local, else file fallback).

    A bubble is confused when its mean is closer to the threshold than
    ``GLOBAL_THRESHOLD_MARGIN`` (the band edge itself is not confused), or when it
    is nearly half filled and still within ``FILL_GRAYNESS_REACH_MARGINS`` margins.
    """
    margin = confusion_margin(params)
    distance = abs(float(mean_value) - float(decision_threshold))
    grayness = fill_grayness(mean_value)
    gray_and_close = (
        grayness >= FILL_GRAYNESS_CUTOFF
        and distance < FILL_GRAYNESS_REACH_MARGINS * margin
    )
    return BubbleConfusion(
        mark_state="marked" if mean_value < decision_threshold else "unmarked",
        threshold_clarity=round(min(1.0, distance / margin), 4),
        fill_grayness=grayness,
        in_confusion_zone=distance < margin or gray_and_close,
    )


class BubbleConfidenceScorer(Protocol):
    """Strategy for turning bubble means into a 0-1 confidence report."""

    def score_field(
        self,
        mean_values: list[float],
        params: ThresholdingConfidenceParams,
    ) -> FieldConfidenceReport: ...

    def score_sheet(self, field_confidences: list[float]) -> float: ...


# Steeper than quadratic so a typical white sheet (mean ~214) clears 0.9.
_UNIFORM_GRAYNESS_POWER = 2.5


def uniform_field_confidence(mean_values: list[float]) -> float:
    """Confidence of a field whose bubbles are alike: 1 when clearly empty or filled.

    Falls as the shared mean nears half fill (``1 - grayness**2.5``), so a white
    sheet reads ~0.9 and a mid-grey one near 0.
    """
    grayness = fill_grayness(sum(mean_values) / len(mean_values))
    return round(1.0 - grayness**_UNIFORM_GRAYNESS_POWER, 4)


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
            mark_state = "marked" if mean < split_mean else "unmarked"
            threshold_clarity = min(1.0, abs(mean - split_mean) / margin)
            bubbles.append(
                BubbleMarkClarity(mean, mark_state, round(threshold_clarity, 4))
            )

        if max_jump < params.min_jump:
            # No marked/unmarked groups: judge how clearly the whole field reads.
            confidence = uniform_field_confidence(values)
            bubbles = [
                BubbleMarkClarity(bubble.mean_value, bubble.mark_state, confidence)
                for bubble in bubbles
            ]
        else:
            mean_clarity = sum(bubble.threshold_clarity for bubble in bubbles) / len(
                bubbles
            )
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
        params or ThresholdingConfidenceParams.create_from_tuning(),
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
    base = ThresholdingConfidenceParams.create_from_tuning()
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
    resolved = params or ThresholdingConfidenceParams.create_from_tuning()
    field_scores = [
        active.score_field(means, resolved).confidence for means in field_mean_lists
    ]
    return active.score_sheet(field_scores)
