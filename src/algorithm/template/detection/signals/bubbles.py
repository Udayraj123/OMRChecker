# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bubble-threshold signal attrs: means on detect leaves, real thresholds on reduce."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    ThresholdingConfidenceParams,
    bubble_field_confidence_report,
    bubble_sheet_confidence_score,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    FALLBACK_LOOSENESS,
    sheet_thresholding_from,
)
from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    global_threshold,
)
from src.algorithm.template.detection.signals.contract import register_signal_adapter
from src.processors.constants import FieldDetectionType

if TYPE_CHECKING:
    from src.algorithm.template.detection.template_file_runner import TemplateFileRunner


def _bay_activity_low_confidence_below(
    template_file_runner: TemplateFileRunner,
) -> float | None:
    tuning = getattr(template_file_runner, "tuning_config", None)
    outputs = getattr(tuning, "outputs", None) if tuning is not None else None
    bay_activity = (
        getattr(outputs, "bay_activity", None) if outputs is not None else None
    )
    raw = (
        getattr(bay_activity, "low_confidence_below", None)
        if bay_activity is not None
        else None
    )
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(bay_activity, dict):
        value = bay_activity.get("low_confidence_below")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _thresholding_params(
    template_file_runner: TemplateFileRunner | None = None,
) -> ThresholdingConfidenceParams:
    if template_file_runner is None:
        return ThresholdingConfidenceParams.from_tuning()
    tuning = getattr(template_file_runner, "tuning_config", None)
    thresholding = getattr(tuning, "thresholding", None) if tuning is not None else None
    return ThresholdingConfidenceParams.from_tuning(thresholding)


def _bubble_item_from_mean(
    item: object, field_label: str | None = None
) -> dict[str, object]:
    mean_value = round(float(item.mean_value), 2)  # type: ignore[attr-defined]
    # Scanbox fill proxy: darker mean → higher fill (factory3d detect confidence).
    blackness = round(max(0.0, min(255.0, 255.0 - float(mean_value))), 2)
    fill_pct = round(blackness / 255.0, 4)
    reference = getattr(item, "item_reference", None)
    field = field_label
    name = None
    bubble = None
    if reference is not None:
        field = (
            str(
                getattr(reference, "field_label", None)
                or getattr(reference, "plot_bin_name", None)
                or field
                or ""
            )
            or None
        )
        name = str(getattr(reference, "name", "") or "") or None
        bubble_value = getattr(reference, "bubble_value", None)
        bubble = str(bubble_value) if bubble_value is not None else None
    row: dict[str, object] = {
        "mean": mean_value,
        "blackness": blackness,
        "fill_pct": fill_pct,
    }
    if field:
        row["field"] = field
    if name:
        row["name"] = name
    if bubble is not None:
        row["bubble"] = bubble
    return row


def _field_bubble_items_from_runner(
    template_file_runner: TemplateFileRunner,
) -> tuple[list[list[float]], list[dict[str, object]]]:
    bubbles_runner = template_file_runner.field_detection_type_file_runners.get(
        FieldDetectionType.BUBBLES_THRESHOLD
    )
    if bubbles_runner is None:
        return [], []
    detection = bubbles_runner.get_file_level_detection_aggregates()
    if not isinstance(detection, dict):
        return [], []
    by_label = detection.get("field_label_wise_aggregates")
    if not isinstance(by_label, dict):
        return [], []
    field_lists: list[list[float]] = []
    items: list[dict[str, object]] = []
    for field_label, aggregates in by_label.items():
        if not isinstance(aggregates, dict):
            continue
        bubble_means = aggregates.get("field_bubble_means") or []
        values = [float(item.mean_value) for item in bubble_means]
        if not values:
            continue
        field_lists.append(values)
        label = str(field_label) if field_label is not None else None
        items.extend(_bubble_item_from_mean(item, label) for item in bubble_means)
    return field_lists, items


class BubblesThresholdSignalAdapter:
    field_detection_type = FieldDetectionType.BUBBLES_THRESHOLD

    def detection_attrs(self, detection: object) -> dict[str, object]:
        bubble_means = getattr(detection, "field_bubble_means", None)
        if not bubble_means:
            return {}
        values = [float(item.mean_value) for item in bubble_means]
        if not values:
            return {}
        report = bubble_field_confidence_report(values)
        field = getattr(detection, "field", None)
        field_label = str(getattr(field, "field_label", "") or "") or None
        items = [_bubble_item_from_mean(item, field_label) for item in bubble_means]
        return {
            "strategy": "bubbles_threshold",
            # Faceplate μ only — min/max/count / parallel bubble_means dropped;
            # walls read bubble_items[].mean (and fill_pct).
            "mean_avg": round(sum(values) / len(values), 2),
            "bubble_items": items,
            # Gap + per-bubble distance to gray/black split (not the doubt dump).
            "confidence": report.confidence,
            "confidence_min_bubble": report.min_bubble_clarity,
            "confidence_max_jump": report.max_jump,
            "confidence_split_mean": report.split_mean,
        }

    def interpretation_attrs(self, interpretation: object) -> dict[str, object]:
        local = getattr(interpretation, "local_threshold_for_field", None)
        if not isinstance(local, (int, float)):
            return {}
        attrs: dict[str, object] = {
            "local_threshold_for_field": round(float(local), 2),
        }
        fallback = getattr(interpretation, "file_level_fallback_threshold", None)
        if isinstance(fallback, (int, float)):
            attrs["file_level_fallback_threshold"] = round(float(fallback), 2)
        return attrs

    def reduce_attrs(
        self, template_file_runner: TemplateFileRunner
    ) -> dict[str, object]:
        bubbles_runner = template_file_runner.field_detection_type_file_runners.get(
            FieldDetectionType.BUBBLES_THRESHOLD
        )
        if bubbles_runner is None:
            return {}
        aggregates = bubbles_runner.get_file_level_interpretation_aggregates()
        if not isinstance(aggregates, dict):
            return {}
        attrs: dict[str, object] = {"strategy": "bubbles_threshold"}
        fallback = aggregates.get("file_level_fallback_threshold")
        outlier = aggregates.get("outlier_deviation_threshold_for_file")
        if isinstance(fallback, (int, float)):
            attrs["file_level_fallback_threshold"] = round(float(fallback), 2)
        if isinstance(outlier, (int, float)):
            attrs["outlier_deviation_threshold_for_file"] = round(float(outlier), 2)
        low_below = _bay_activity_low_confidence_below(template_file_runner)
        if low_below is not None:
            attrs["low_confidence_below"] = low_below
        params = _thresholding_params(template_file_runner)
        field_lists, bubble_items = _field_bubble_items_from_runner(
            template_file_runner
        )
        if field_lists:
            attrs["sheet_confidence"] = bubble_sheet_confidence_score(
                field_lists, params=params
            )
            # Sorted items only — walls use sorted_bubble_items[].mean (no parallel
            # sorted_bubble_means list).
            flat = sorted(value for field in field_lists for value in field)
            attrs["sorted_bubble_items"] = sorted(
                bubble_items,
                key=lambda row: float(row["mean"]),  # type: ignore[arg-type]
            )
            tuning = getattr(template_file_runner, "tuning_config", None)
            thresholding_opts = (
                getattr(tuning, "thresholding", {}) if tuning is not None else {}
            )
            thresholding = sheet_thresholding_from(thresholding_opts)
            global_result = global_threshold(
                flat,
                thresholding.global_page_threshold,
                thresholding.min_jump,
                thresholding.jump_delta,
                FALLBACK_LOOSENESS,
            )
            attrs["debug_threshold"] = round(float(global_result.debug_threshold), 2)
        return attrs


register_signal_adapter(BubblesThresholdSignalAdapter())
