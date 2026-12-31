# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Built-in bay-activity strategies (declarative rules; host mirrors via JSON)."""

from __future__ import annotations

from src.core.run_log.plant_bays import (
    TRACK_BARCODE,
    TRACK_BUBBLES_DETECT,
    TRACK_BUBBLES_INTERPRET,
    TRACK_OCR,
)
from src.visualizers.bay_activity.declarative import (
    CutMatch,
    DeclarativeBayActivityStrategy,
    SignalMatch,
)

# Bubbles bay: per-field means as detection finishes each field.
DetectBubblesStrategy = DeclarativeBayActivityStrategy(
    strategy_id="bubbles_detection",
    bay_ids=frozenset({TRACK_BUBBLES_DETECT}),
    title="bubbles · means · gap (pre-thr)",
    color="#38bdf8",
    normalize_mode="mean_0_255",
    signal_match=SignalMatch(
        kind_prefixes=("omr.file.detection.bubbles_threshold",),
        items_attr="bubble_items",
        unit="mean_0_255",
        latest_event_only=False,
        label_from_field_id=True,
        confidence_attr="confidence",
        confidence_min_bubble_attr="confidence_min_bubble",
        confidence_split_mean_attr="confidence_split_mean",
    ),
)

# Bubbles bay: scanbox fill % (blackness / 255) for confidence tuning.
DetectFillPctStrategy = DeclarativeBayActivityStrategy(
    strategy_id="bubbles_fill_pct",
    bay_ids=frozenset({TRACK_BUBBLES_DETECT}),
    title="bubbles · fill % (blackness)",
    color="#f59e0b",
    normalize_mode="confidence_0_1",
    signal_match=SignalMatch(
        kind_prefixes=("omr.file.detection.bubbles_threshold",),
        items_attr="bubble_items",
        item_value_key="fill_pct",
        unit="confidence_0_1",
        latest_event_only=False,
        label_from_field_id=True,
        confidence_attr="confidence",
        confidence_min_bubble_attr="confidence_min_bubble",
        confidence_split_mean_attr="confidence_split_mean",
    ),
)

# Bubbles bay: sheet sorted means + thr/THR2 (plot_global_threshold).
# Progressive fill uses detection means so the wall is not empty until
# threshold_calculation finishes (same progressive attrs as pre-split).
InterpretBubblesStrategy = DeclarativeBayActivityStrategy(
    strategy_id="bubbles_threshold",
    bay_ids=frozenset({TRACK_BUBBLES_INTERPRET}),
    title="bubbles · means · local + fallback",
    color="#38bdf8",
    normalize_mode="mean_0_255",
    signal_match=SignalMatch(
        kind_prefixes=(
            "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        ),
        items_attr="sorted_bubble_items",
        unit="mean_0_255",
        latest_event_only=True,
        label_from_field_id=False,
        progressive_kind_prefixes=("omr.file.detection.bubbles_threshold",),
        progressive_items_attr="bubble_items",
        confidence_attr="confidence",
        confidence_min_bubble_attr="confidence_min_bubble",
        confidence_split_mean_attr="confidence_split_mean",
    ),
    cut_matches=(
        CutMatch(
            kind_includes="threshold_calculation",
            attr="file_level_fallback_threshold",
            unit="mean_0_255",
            label="thr",
        ),
        CutMatch(
            kind_includes="threshold_calculation",
            attr="debug_threshold",
            unit="mean_0_255",
            label="thr2",
        ),
        CutMatch(
            kind_includes="threshold_calculation",
            attr="low_confidence_below",
            unit="confidence_0_1",
            label="low_confidence_below",
            sets_low_confidence_below=True,
        ),
        CutMatch(
            kind_includes="threshold_calculation",
            attr="sheet_confidence",
            unit="confidence_0_1",
            label="sheet_confidence",
        ),
    ),
)

TextConfidenceStrategy = DeclarativeBayActivityStrategy(
    strategy_id="text_confidence",
    bay_ids=frozenset({TRACK_OCR, TRACK_BARCODE}),
    title="text confidence",
    color="#fbbf24",
    normalize_mode="confidence_0_1",
    signal_match=SignalMatch(
        kind_prefixes=(
            "omr.file.interpretation.ocr",
            "omr.file.interpretation.barcode",
        ),
        value_attr="confidence",
        unit="confidence_0_1",
        confidence_attr="confidence",
    ),
)

EvaluateDurationStrategy = DeclarativeBayActivityStrategy(
    strategy_id="evaluate_duration",
    bay_ids=frozenset({"evaluate"}),
    title="evaluate · stage s",
    color="#4ade80",
    normalize_mode="duration_s",
    signal_match=None,
    duration_as_value=True,
    duration_kind_prefixes=(
        "omr.file.evaluation",
        "omr.file.output_generation",
    ),
)

# Mirror score / explanation already emitted on evaluation spans — not a second UI.
EvaluateScoreStrategy = DeclarativeBayActivityStrategy(
    strategy_id="evaluate_score",
    bay_ids=frozenset({"evaluate"}),
    title="evaluate · score",
    color="#a78bfa",
    normalize_mode="score_raw",
    signal_match=SignalMatch(
        kind_prefixes=("omr.file.evaluation.score_calculation",),
        value_attr="score",
        unit="score",
        label_from_field_id=False,
        latest_event_only=True,
    ),
)

EvaluateExplanationStrategy = DeclarativeBayActivityStrategy(
    strategy_id="evaluate_explanation",
    bay_ids=frozenset({"evaluate"}),
    title="evaluate · explanation",
    color="#f472b6",
    normalize_mode="confidence_0_1",
    signal_match=SignalMatch(
        kind_prefixes=("omr.file.evaluation.explanation_generation",),
        value_attr="explanation_ready",
        unit="flag_0_1",
        label_from_field_id=False,
        latest_event_only=True,
    ),
)

# Reuse interpret-stage sheet_confidence on the evaluate wall (same event attrs).
EvaluateSheetConfidenceStrategy = DeclarativeBayActivityStrategy(
    strategy_id="evaluate_sheet_confidence",
    bay_ids=frozenset({"evaluate"}),
    title="evaluate · sheet confidence",
    color="#38bdf8",
    normalize_mode="confidence_0_1",
    signal_match=SignalMatch(
        kind_prefixes=(
            "omr.file.interpretation.bubbles_threshold.threshold_calculation",
        ),
        value_attr="sheet_confidence",
        unit="confidence_0_1",
        label_from_field_id=False,
        latest_event_only=True,
    ),
    cut_matches=(
        CutMatch(
            kind_includes="threshold_calculation",
            attr="low_confidence_below",
            unit="confidence_0_1",
            label="low_confidence_below",
            sets_low_confidence_below=True,
        ),
    ),
)

DEFAULT_BAY_ACTIVITY_STRATEGIES: tuple[DeclarativeBayActivityStrategy, ...] = (
    DetectBubblesStrategy,
    DetectFillPctStrategy,
    InterpretBubblesStrategy,
    TextConfidenceStrategy,
    EvaluateDurationStrategy,
    EvaluateScoreStrategy,
    EvaluateExplanationStrategy,
    EvaluateSheetConfidenceStrategy,
)
