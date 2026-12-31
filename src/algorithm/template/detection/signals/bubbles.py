# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Bubble-threshold signal attrs: means on detect leaves, real thresholds on reduce."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.algorithm.template.detection.bubbles_threshold.confidence_score import (
    ThresholdingConfidenceParams,
    bubble_confusion,
    bubble_field_confidence_report,
    bubble_sheet_confidence_score,
    confusion_margin,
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
    configured_cutoff = (
        getattr(bay_activity, "low_confidence_below", None)
        if bay_activity is not None
        else None
    )
    if isinstance(configured_cutoff, (int, float)):
        return float(configured_cutoff)
    if isinstance(bay_activity, dict):
        cutoff_value = bay_activity.get("low_confidence_below")
        if isinstance(cutoff_value, (int, float)):
            return float(cutoff_value)
    return None


def _thresholding_params(
    template_file_runner: TemplateFileRunner | None = None,
) -> ThresholdingConfidenceParams:
    if template_file_runner is None:
        return ThresholdingConfidenceParams.create_from_tuning()
    tuning = getattr(template_file_runner, "tuning_config", None)
    thresholding = getattr(tuning, "thresholding", None) if tuning is not None else None
    return ThresholdingConfidenceParams.create_from_tuning(thresholding)


def _bubble_item_from_mean(
    bubble_mean: object, field_label: str | None = None
) -> dict[str, object]:
    rounded_mean = round(float(bubble_mean.mean_value), 2)  # type: ignore[attr-defined]
    # Scanbox fill proxy: darker mean → higher fill (factory3d detect confidence).
    blackness = round(max(0.0, min(255.0, 255.0 - float(rounded_mean))), 2)
    fill_pct = round(blackness / 255.0, 4)
    scan_box = getattr(bubble_mean, "item_reference", None)
    resolved_label = field_label
    scan_box_name = None
    bubble_text = None
    if scan_box is not None:
        resolved_label = (
            str(
                getattr(scan_box, "field_label", None)
                or getattr(scan_box, "plot_bin_name", None)
                or resolved_label
                or ""
            )
            or None
        )
        scan_box_name = str(getattr(scan_box, "name", "") or "") or None
        bubble_value = getattr(scan_box, "bubble_value", None)
        bubble_text = str(bubble_value) if bubble_value is not None else None
    bubble_item: dict[str, object] = {
        "mean": rounded_mean,
        "blackness": blackness,
        "fill_pct": fill_pct,
    }
    if resolved_label:
        bubble_item["field"] = resolved_label
    if scan_box_name:
        bubble_item["name"] = scan_box_name
    if bubble_text is not None:
        bubble_item["bubble"] = bubble_text
    return bubble_item


def _bubble_center_px(bubble_mean: object) -> dict[str, float]:
    """Centre and size of the bubble's read rectangle in processed-sheet pixels."""
    scan_box = getattr(bubble_mean, "item_reference", None)
    shifted = getattr(scan_box, "get_shifted_position", None)
    dimensions = getattr(scan_box, "bubble_dimensions", None)
    if not callable(shifted) or not isinstance(dimensions, (tuple, list)):
        return {}
    position = shifted()
    if not isinstance(position, (tuple, list)):
        return {}
    x, y = position
    width, height = dimensions
    return {
        "center_x_px": round(float(x) + float(width) / 2, 1),
        "center_y_px": round(float(y) + float(height) / 2, 1),
        "bubble_width_px": round(float(width), 1),
        "bubble_height_px": round(float(height), 1),
    }


def _field_bubble_items_from_runner(
    template_file_runner: TemplateFileRunner,
) -> tuple[list[list[float]], list[dict[str, object]]]:
    bubbles_runner = template_file_runner.field_detection_type_file_runners.get(
        FieldDetectionType.BUBBLES_THRESHOLD
    )
    if bubbles_runner is None:
        return [], []
    detection_aggregates = bubbles_runner.get_file_level_detection_aggregates()
    if not isinstance(detection_aggregates, dict):
        return [], []
    by_label = detection_aggregates.get("field_label_wise_aggregates")
    if not isinstance(by_label, dict):
        return [], []
    field_mean_lists: list[list[float]] = []
    bubble_items: list[dict[str, object]] = []
    for field_label, aggregates in by_label.items():
        if not isinstance(aggregates, dict):
            continue
        bubble_means = aggregates.get("field_bubble_means") or []
        mean_values = [float(bubble_mean.mean_value) for bubble_mean in bubble_means]
        if not mean_values:
            continue
        field_mean_lists.append(mean_values)
        label = str(field_label) if field_label is not None else None
        bubble_items.extend(
            _bubble_item_from_mean(bubble_mean, label) for bubble_mean in bubble_means
        )
    return field_mean_lists, bubble_items


def _confusion_attrs(
    interpretation: object, decision_threshold: float
) -> dict[str, object]:
    """Per-bubble ``mark_state``, ``threshold_clarity``, ``fill_grayness`` and ``in_confusion_zone``."""
    bubble_means = getattr(interpretation, "field_bubble_means", None)
    if not bubble_means:
        return {}
    tuning = getattr(interpretation, "tuning_config", None)
    thresholding = getattr(tuning, "thresholding", None) if tuning is not None else None
    params = ThresholdingConfidenceParams.create_from_tuning(thresholding)
    field = getattr(interpretation, "field", None)
    field_label = str(getattr(field, "field_label", "") or "") or None
    bubble_items: list[dict[str, object]] = []
    for bubble_mean in bubble_means:
        bubble_item = _bubble_item_from_mean(bubble_mean, field_label)
        confusion = bubble_confusion(
            float(bubble_mean.mean_value), decision_threshold, params
        )
        bubble_item["mark_state"] = confusion.mark_state
        bubble_item["threshold_clarity"] = confusion.threshold_clarity
        bubble_item["fill_grayness"] = confusion.fill_grayness
        bubble_item["in_confusion_zone"] = confusion.in_confusion_zone
        bubble_items.append(bubble_item)
    return {"bubble_items": bubble_items, "confusion_cutoff": confusion_margin(params)}


class BubblesThresholdSignalAdapter:
    field_detection_type = FieldDetectionType.BUBBLES_THRESHOLD

    def get_detection_attrs(self, detection: object) -> dict[str, object]:
        bubble_means = getattr(detection, "field_bubble_means", None)
        if not bubble_means:
            return {}
        mean_values = [float(bubble_mean.mean_value) for bubble_mean in bubble_means]
        if not mean_values:
            return {}
        confidence_report = bubble_field_confidence_report(mean_values)
        field = getattr(detection, "field", None)
        field_label = str(getattr(field, "field_label", "") or "") or None
        bubble_items = [
            {
                **_bubble_item_from_mean(bubble_mean, field_label),
                **_bubble_center_px(bubble_mean),
            }
            for bubble_mean in bubble_means
        ]
        return {
            "strategy": "bubbles_threshold",
            # Faceplate μ only — min/max/count / parallel bubble_means dropped;
            # walls read bubble_items[].mean (and fill_pct).
            "mean_avg": round(sum(mean_values) / len(mean_values), 2),
            "bubble_items": bubble_items,
            # Gap + per-bubble distance to gray/black split (not the doubt dump).
            "confidence": confidence_report.confidence,
            "confidence_min_bubble": confidence_report.min_bubble_clarity,
            "confidence_max_jump": confidence_report.max_jump,
            "confidence_split_mean": confidence_report.split_mean,
        }

    def get_interpretation_attrs(self, interpretation: object) -> dict[str, object]:
        local_threshold = getattr(interpretation, "local_threshold_for_field", None)
        fallback_threshold = getattr(
            interpretation, "file_level_fallback_threshold", None
        )
        attrs: dict[str, object] = {}
        if isinstance(local_threshold, (int, float)):
            attrs["local_threshold_for_field"] = round(float(local_threshold), 2)
        if isinstance(fallback_threshold, (int, float)):
            attrs["file_level_fallback_threshold"] = round(float(fallback_threshold), 2)
        decision_threshold = (
            local_threshold
            if isinstance(local_threshold, (int, float))
            else fallback_threshold
        )
        if isinstance(decision_threshold, (int, float)):
            attrs.update(_confusion_attrs(interpretation, float(decision_threshold)))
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
        template = getattr(template_file_runner, "template", None)
        template_dimensions = getattr(template, "template_dimensions", None)
        if template_dimensions:
            attrs["sheet_dimensions_px"] = [int(side) for side in template_dimensions]
        fallback_threshold = aggregates.get("file_level_fallback_threshold")
        outlier_threshold = aggregates.get("outlier_deviation_threshold_for_file")
        if isinstance(fallback_threshold, (int, float)):
            attrs["file_level_fallback_threshold"] = round(float(fallback_threshold), 2)
        if isinstance(outlier_threshold, (int, float)):
            attrs["outlier_deviation_threshold_for_file"] = round(
                float(outlier_threshold), 2
            )
        low_confidence_below = _bay_activity_low_confidence_below(template_file_runner)
        if low_confidence_below is not None:
            attrs["low_confidence_below"] = low_confidence_below
        params = _thresholding_params(template_file_runner)
        field_mean_lists, bubble_items = _field_bubble_items_from_runner(
            template_file_runner
        )
        if field_mean_lists:
            attrs["sheet_confidence"] = bubble_sheet_confidence_score(
                field_mean_lists, params=params
            )
            # Sorted items only — walls use sorted_bubble_items[].mean (no parallel
            # sorted_bubble_means list).
            sorted_means = sorted(
                mean_value
                for field_means in field_mean_lists
                for mean_value in field_means
            )
            attrs["sorted_bubble_items"] = sorted(
                bubble_items,
                key=lambda row: float(row["mean"]),  # type: ignore[arg-type]
            )
            tuning = getattr(template_file_runner, "tuning_config", None)
            thresholding_options = (
                getattr(tuning, "thresholding", {}) if tuning is not None else {}
            )
            thresholding = sheet_thresholding_from(thresholding_options)
            global_result = global_threshold(
                sorted_means,
                thresholding.global_page_threshold,
                thresholding.min_jump,
                thresholding.jump_delta,
                FALLBACK_LOOSENESS,
            )
            attrs["debug_threshold"] = round(float(global_result.debug_threshold), 2)
        return attrs


register_signal_adapter(BubblesThresholdSignalAdapter())
