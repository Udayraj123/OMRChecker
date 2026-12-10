# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.metrics import FieldTypeMetrics
from src.utils.logger import logger

if TYPE_CHECKING:
    from src.algorithm.template.detection.bubbles_threshold.bubble_field_detection import (
        BubbleMeanValue,
    )
    from src.algorithm.template.detection.bubbles_threshold.objects import (
        BubblesFieldInterpretation,
    )
    from src.algorithm.template.layout.field.base import Field


class BubblesThresholdMetrics(FieldTypeMetrics):
    @override
    def calculate_field_confidence_metrics(
        self, field_interpretation: BubblesFieldInterpretation, tuning_config
    ) -> dict:
        return self.calculate_bubble_confidence_metrics(
            field_interpretation.field,
            field_interpretation.field_bubble_means,
            tuning_config,
            field_interpretation.local_threshold_for_field,
            field_interpretation.file_level_fallback_threshold,
            field_interpretation.local_max_jump,
            field_interpretation.global_max_jump,
        )

    @override
    def get_image_metrics_section(self, interpretation_aggregates_for_file) -> dict:
        return {
            "file_level_fallback_threshold": interpretation_aggregates_for_file[
                "file_level_fallback_threshold"
            ],
            "confidence_metrics_for_file": interpretation_aggregates_for_file[
                "confidence_metrics_for_file"
            ],
        }

    @staticmethod
    def calculate_bubble_confidence_metrics(  # noqa: C901, PLR0913
        field: Field,
        # TODO: call from FieldInterpretation? using bubble_interpretations?
        field_bubble_means: list[BubbleMeanValue],
        config,
        local_threshold_for_field,
        file_level_fallback_threshold,
        local_max_jump,
        global_max_jump,
    ):
        (
            MIN_JUMP,  # noqa: N806
            GLOBAL_THRESHOLD_MARGIN,  # noqa: N806
            MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK,  # noqa: N806
            CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY,  # noqa: N806
        ) = map(
            config.thresholding.get,
            [
                "MIN_JUMP",
                "GLOBAL_THRESHOLD_MARGIN",
                "MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK",
                "CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY",
            ],
        )
        bubbles_in_doubt = {
            "by_disparity": [],
            "by_jump": [],
            "global_higher": [],
            "global_lower": [],
        }

        # Main detection logic:
        for bubble in field_bubble_means:
            global_bubble_is_marked = file_level_fallback_threshold > bubble.mean_value
            local_bubble_is_marked = local_threshold_for_field > bubble.mean_value
            # 1. Disparity in global/local threshold output
            if global_bubble_is_marked != local_bubble_is_marked:
                bubbles_in_doubt["by_disparity"].append(bubble)
        # 5. High confidence if the gap is very large compared to MIN_JUMP
        is_global_jump_confident = (
            global_max_jump > MIN_JUMP + CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY
        )
        is_local_jump_confident = (
            local_max_jump > MIN_JUMP + CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY
        )

        thresholds_string = f"global={round(file_level_fallback_threshold, 2)} local={round(local_threshold_for_field, 2)} global_margin={GLOBAL_THRESHOLD_MARGIN}"
        jumps_string = f"global_max_jump={round(global_max_jump, 2)} local_max_jump={round(local_max_jump, 2)} MIN_JUMP={MIN_JUMP} SURPLUS={CONFIDENT_JUMP_SURPLUS_FOR_DISPARITY}"
        if len(bubbles_in_doubt["by_disparity"]) > 0:
            logger.warning(
                f"found disparity in field: {field.field_label}",
                list(map(str, bubbles_in_doubt["by_disparity"])),
                thresholds_string,
            )
            # 5.2 if the gap is very large compared to MIN_JUMP, but still there is disparity
            if is_global_jump_confident:
                logger.warning(
                    "is_global_jump_confident but still has disparity",
                    jumps_string,
                )
            elif is_local_jump_confident:
                logger.warning(
                    "is_local_jump_confident but still has disparity",
                    jumps_string,
                )
        else:
            # Note: debug logs are disabled by default
            logger.debug(
                f"party_matched for field: {field.field_label}",
                thresholds_string,
            )

            # 5.1 High confidence if the gap is very large compared to MIN_JUMP
            if is_local_jump_confident:
                # Higher weightage for confidence
                logger.debug(
                    "is_local_jump_confident => increased confidence",
                    jumps_string,
                )
            # No output disparity, but -
            # 2.1 global threshold is "too close" to lower bubbles
            bubbles_in_doubt["global_lower"] = [
                bubble
                for bubble in field_bubble_means
                if max(
                    GLOBAL_THRESHOLD_MARGIN,
                    file_level_fallback_threshold - bubble.mean_value,
                )
                < GLOBAL_THRESHOLD_MARGIN
            ]

            if len(bubbles_in_doubt["global_lower"]) > 0:
                logger.warning(
                    'bubbles_in_doubt["global_lower"]',
                    list(map(str, bubbles_in_doubt["global_lower"])),
                )
            # 2.2 global threshold is "too close" to higher bubbles
            bubbles_in_doubt["global_higher"] = [
                bubble
                for bubble in field_bubble_means
                if max(
                    GLOBAL_THRESHOLD_MARGIN,
                    bubble.mean_value - file_level_fallback_threshold,
                )
                < GLOBAL_THRESHOLD_MARGIN
            ]

            if len(bubbles_in_doubt["global_higher"]) > 0:
                logger.warning(
                    'bubbles_in_doubt["global_higher"]',
                    list(map(str, bubbles_in_doubt["global_higher"])),
                )

            # 3. local jump outliers are close to the configured min_jump but below it.
            # Note: This factor indicates presence of cases like partially filled bubbles,
            # mis-aligned box boundaries or some form of unintentional marking over the bubble
            if len(field_bubble_means) > 1:
                jumps_in_bubble_means = (
                    BubblesThresholdMetrics.get_jumps_in_bubble_means(
                        field_bubble_means
                    )
                )
                bubbles_in_doubt["by_jump"] = [
                    bubble
                    for jump, bubble in jumps_in_bubble_means
                    if max(
                        MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK,
                        MIN_JUMP - jump,
                    )
                    < MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK
                ]

                if len(bubbles_in_doubt["by_jump"]) > 0:
                    logger.warning(
                        'bubbles_in_doubt["by_jump"]',
                        list(map(str, bubbles_in_doubt["by_jump"])),
                    )
                    logger.warning(
                        list(map(str, jumps_in_bubble_means)),
                    )

                # TODO: aggregate the bubble metrics into the Field objects
        return {
            "bubbles_in_doubt": bubbles_in_doubt,
            "is_global_jump_confident": is_global_jump_confident,
            "is_local_jump_confident": is_local_jump_confident,
            "local_max_jump": local_max_jump,
            "field_label": field.field_label,
        }

    @staticmethod
    def get_jumps_in_bubble_means(field_bubble_means: list[BubbleMeanValue]):
        # get sorted array
        sorted_field_bubble_means = sorted(
            field_bubble_means,
            key=lambda bubble: bubble.mean_value,
        )
        # get jumps
        jumps_in_bubble_means = []
        previous_bubble = sorted_field_bubble_means[0]
        previous_mean = previous_bubble.mean_value
        for i in range(1, len(sorted_field_bubble_means)):
            bubble = sorted_field_bubble_means[i]
            current_mean = bubble.mean_value
            jumps_in_bubble_means.append(
                [
                    round(current_mean - previous_mean, 2),
                    previous_bubble,
                ]
            )
            previous_bubble = bubble
            previous_mean = current_mean
        return jumps_in_bubble_means
