# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Stateful bubble objects used by the pipeline (OpenCV reads, drawing hooks, aggregates).

The decisions they report come from the pure modules next to this file (stats, detection,
bubble_interpretation, interpretation, interpretation_pass); those are the port scope.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.interpretation import FieldInterpretation
from src.algorithm.template.detection.base.interpretation_pass import (
    FieldTypeInterpretationPass,
)
from src.algorithm.template.detection.bubbles_threshold.bubble_decisions import (
    concatenate_marked_values,
    is_multi_marked,
)
from src.algorithm.template.detection.bubbles_threshold.bubble_interpretation import (
    classify_bubble,
)
from src.algorithm.template.detection.bubbles_threshold.global_threshold_plot import (
    plot_field_local_threshold,
    plot_global_threshold,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation import (
    decide_field_marks,
)
from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    FALLBACK_LOOSENESS,
    fallback_max_jump,
    fallback_threshold,
    outlier_deviation_threshold,
    sheet_thresholding_from,
)
from src.algorithm.template.detection.bubbles_threshold.mean_value_with_source import (
    MeanValueWithSource,
)
from src.algorithm.template.detection.bubbles_threshold.stats import mean_value_std
from src.algorithm.template.detection.bubbles_threshold.thresholds import (
    global_threshold,
)
from src.algorithm.template.layout.field.base import Field
from src.utils.debug_images import DebugLevel
from src.utils.logger import logger
from src.utils.parsing import default_dump
from src.utils.stats import NumberAggregate

if TYPE_CHECKING:
    from src.algorithm.template.detection.bubbles_threshold.bubble_field_detection import (
        BubbleMeanValue,
    )


class FieldMeansStdDev(MeanValueWithSource[Field]):
    def __init__(self, field_bubble_means: list[BubbleMeanValue], field: Field) -> None:
        mean_value = mean_value_std([item.mean_value for item in field_bubble_means])

        super().__init__(mean_value, field)

    def to_json(self):
        return {"mean_value": default_dump(self.mean_value)}


class BubbleInterpretation:
    def __init__(self, field_bubble_mean: BubbleMeanValue, local_threshold) -> None:
        self.is_attempted = None
        self.mean_value = field_bubble_mean.mean_value
        self.bubble_value = field_bubble_mean.item_reference.bubble_value
        self.local_threshold = local_threshold
        # TODO: decouple this -  needed for drawing (else not needed here?)
        self.item_reference = field_bubble_mean.item_reference

        self.update_attempted_state(local_threshold)

    def update_attempted_state(self, local_threshold):
        is_attempted = classify_bubble(self.mean_value, local_threshold).is_attempted
        self.is_attempted = is_attempted
        return is_attempted

    def to_json(self) -> dict:
        return {
            "bubble_value": self.bubble_value,
            "mean_value": float(self.mean_value),
            "local_threshold": float(self.local_threshold),
            "is_attempted": bool(self.is_attempted),
        }

    @override
    def __str__(self) -> str:
        return f"{self.item_reference} : {round(self.mean_value, 2)} {'*' if self.is_attempted else ''}"


class BubblesFieldInterpretation(FieldInterpretation):
    def __init__(
        self,
        tuning_config,
        field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> None:
        self.bubble_interpretations: list[BubbleInterpretation] = []
        super().__init__(
            tuning_config,
            field,
            file_level_detection_aggregates,
            file_level_interpretation_aggregates,
        )

    @override
    def get_field_interpretation_string(self):
        return concatenate_marked_values(
            [item.bubble_value for item in self.bubble_interpretations],
            [bool(item.is_attempted) for item in self.bubble_interpretations],
            self.empty_value,
        )

    @override
    def to_json(self) -> dict:
        return {
            **super().to_json(),
            "bubble_interpretations": self.bubble_interpretations,
        }

    @override
    def run_interpretation(
        self,
        field: Field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> None:
        self.initialize_from_file_level_aggregates(
            field, file_level_detection_aggregates, file_level_interpretation_aggregates
        )

        self.update_local_threshold_for_field()
        self.update_interpretations_for_field()

        # TODO: find a better lifecycle hook to call this function -
        self.update_multi_marked_flag()
        self._maybe_plot_field_local_threshold()

    def initialize_from_file_level_aggregates(
        self,
        field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> None:
        field_label = field.field_label

        # TODO: key these aggregates by field.id
        field_level_detection_aggregates = file_level_detection_aggregates[
            "field_label_wise_aggregates"
        ][field_label]
        self.field_bubble_means = field_level_detection_aggregates["field_bubble_means"]

        self.field_bubble_means_std = field_level_detection_aggregates[
            "field_bubble_means_std"
        ]

        self.file_level_fallback_threshold = file_level_interpretation_aggregates[
            "file_level_fallback_threshold"
        ]

        self.outlier_deviation_threshold_for_file = (
            file_level_interpretation_aggregates["outlier_deviation_threshold_for_file"]
        )
        self.global_max_jump = file_level_interpretation_aggregates["global_max_jump"]

        # TODO: try out using additional fallbacks available

    def update_local_threshold_for_field(self) -> None:
        config = self.tuning_config

        reading = decide_field_marks(
            [item.mean_value for item in self.field_bubble_means],
            self.field_bubble_means_std.mean_value,
            self.outlier_deviation_threshold_for_file,
            self.file_level_fallback_threshold,
            config.thresholding.MIN_JUMP,
            config.thresholding.MIN_GAP_TWO_BUBBLES,
            config.thresholding.MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK,
        )
        self.local_threshold_for_field = reading.local_threshold
        self.local_max_jump = reading.local_max_jump

    def update_interpretations_for_field(self) -> None:
        self.bubble_interpretations: list[BubbleInterpretation] = []

        # Main detection/thresholding logic here:
        for field_bubble_mean in self.field_bubble_means:
            self.bubble_interpretations.append(
                BubbleInterpretation(field_bubble_mean, self.local_threshold_for_field)
            )

    def update_multi_marked_flag(self) -> None:
        self.is_multi_marked = is_multi_marked(
            [bool(item.is_attempted) for item in self.bubble_interpretations]
        )

    def _maybe_plot_field_local_threshold(self) -> None:
        # Level 6 (ALL): same series the detect-room flipbook paints.
        if self.tuning_config.outputs.show_image_level < DebugLevel.ALL:
            return
        field_label = getattr(self.field, "field_label", None) or "field"
        plot_field_local_threshold(
            self.field_bubble_means,
            f"Field means · {field_label}",
            float(self.local_threshold_for_field),
            float(self.file_level_fallback_threshold),
        )


class BubblesThresholdInterpretationPass(FieldTypeInterpretationPass):
    def __init__(self, tuning_config, field_detection_type) -> None:
        super().__init__(tuning_config, field_detection_type)

    # Note: This is used by parent to generate the interpretation: detected string etc
    @override
    def get_field_interpretation(
        self,
        field: Field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> BubblesFieldInterpretation:
        tuning_config = self.tuning_config
        return BubblesFieldInterpretation(
            # TODO: [think] on what should be the place for file level thresholds - interpretation vs detection (or middle)
            # ... As file_level_interpretation_aggregates["field_label_wise_aggregates"] is not filled yet!
            tuning_config,
            field,
            file_level_detection_aggregates,
            file_level_interpretation_aggregates,
        )

    @override
    def initialize_file_level_aggregates(
        self,
        file_path,
        field_detection_type_wise_detection_aggregates,
        field_label_wise_detection_aggregates,
    ) -> None:
        super().initialize_file_level_aggregates(
            file_path,
            field_detection_type_wise_detection_aggregates,
            field_label_wise_detection_aggregates,
        )
        # Note: we also have access to other detectors aggregates if for any conditionally interpretation in future.
        own_file_level_detection_aggregates = (
            field_detection_type_wise_detection_aggregates[self.field_detection_type]
        )
        file_field_std_devs = own_file_level_detection_aggregates[
            "all_field_bubble_means_std"
        ]
        outlier_deviation_threshold_for_file = self.get_outlier_deviation_threshold(
            file_path, file_field_std_devs
        )

        file_bubble_means = own_file_level_detection_aggregates[
            "all_field_bubble_means"
        ]
        file_level_fallback_threshold = self.get_fallback_threshold(
            file_path, file_bubble_means
        )
        global_max_jump = fallback_max_jump(
            [item.mean_value for item in file_bubble_means],
            sheet_thresholding_from(self.tuning_config.thresholding),
        )

        logger.debug(
            f"Thresholding: \t file_level_fallback_threshold: {round(file_level_fallback_threshold, 2)} \tglobal_std_THR: {round(outlier_deviation_threshold_for_file, 2)}\t{'(Looks like a Xeroxed OMR)' if (file_level_fallback_threshold == 255) else ''}"
        )
        # TODO: return bubble_field_type_wise(MCQ/INT/CUSTOM_1/CUSTOM_2) thresholds too - for interpretation?
        self.merge_file_level_aggregates(
            {
                "file_level_fallback_threshold": file_level_fallback_threshold,
                "global_max_jump": global_max_jump,
                "outlier_deviation_threshold_for_file": outlier_deviation_threshold_for_file,
                "field_label_wise_local_thresholds": {},
                "bubble_field_type_wise_thresholds": {},
                "all_fields_local_thresholds": NumberAggregate(),
                "field_wise_confidence_metrics": {},
            }
        )

    def get_outlier_deviation_threshold(self, file_path, file_field_std_devs):
        thresholding = sheet_thresholding_from(self.tuning_config.thresholding)
        field_stds = [item.mean_value for item in file_field_std_devs]
        if self.tuning_config.outputs.show_image_level >= DebugLevel.ALL:
            result = global_threshold(
                field_stds,
                thresholding.global_page_threshold_std,
                thresholding.min_jump_std,
                thresholding.jump_delta_std,
            )
            plot_global_threshold(
                file_field_std_devs,
                f"Field-wise Std-dev Plot for {file_path}",
                result.threshold,
                result.debug_threshold,
            )
        return outlier_deviation_threshold(field_stds, thresholding)

    def get_fallback_threshold(self, file_path, file_bubble_means) -> float:
        thresholding = sheet_thresholding_from(self.tuning_config.thresholding)
        means = [item.mean_value for item in file_bubble_means]
        if self.tuning_config.outputs.show_image_level >= DebugLevel.ALL:
            result = global_threshold(
                means,
                thresholding.global_page_threshold,
                thresholding.min_jump,
                thresholding.jump_delta,
                FALLBACK_LOOSENESS,
            )
            plot_global_threshold(
                file_bubble_means,
                f"Mean Intensity Barplot: {file_path}",
                result.threshold,
                result.debug_threshold,
            )
        return fallback_threshold(means, thresholding)

    @override
    def update_field_level_aggregates_on_processed_field_interpretation(
        self, field: Field, field_interpretation: BubblesFieldInterpretation
    ) -> None:
        super().update_field_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation
        )
        # TODO: get this object from field_interpretation through a function?
        self.merge_field_level_aggregates(
            {
                # TODO: move is_multi_marked logic to a parent class(or make copy in parent)
                "is_multi_marked": field_interpretation.is_multi_marked,
                "local_threshold_for_field": field_interpretation.local_threshold_for_field,
                "bubble_interpretations": field_interpretation.bubble_interpretations,
            }
        )

    @override
    def update_file_level_aggregates_on_processed_field_interpretation(
        self,
        field,
        field_interpretation: BubblesFieldInterpretation,
        field_level_aggregates,
    ) -> None:
        super().update_file_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation, field_level_aggregates
        )
        self.file_level_aggregates["all_fields_local_thresholds"].push(
            field_interpretation.local_threshold_for_field, field
        )

        # TODO: update bubble_field_type_wise_thresholds
