# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.detection_pass import FieldTypeDetectionPass
from src.algorithm.template.detection.bubbles_threshold.bubble_field_detection import (
    BubblesFieldDetection,
)
from src.algorithm.template.detection.bubbles_threshold.objects import (
    FieldStdMeanValue,
)
from src.utils.stats import NumberAggregate

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field
    from src.algorithm.template.layout.field.bubble_field import BubbleField


class BubblesThresholdDetectionPass(FieldTypeDetectionPass):
    def __init__(self, tuning_config, field_detection_type) -> None:
        super().__init__(tuning_config, field_detection_type)

    # Note: This is used by parent to generate the detection
    @override
    def get_field_detection(
        self, field: BubbleField, gray_image, colored_image
    ) -> BubblesFieldDetection:
        return BubblesFieldDetection(field, gray_image, colored_image)

    @override
    def initialize_directory_level_aggregates(self, initial_directory_path) -> None:
        super().initialize_directory_level_aggregates(initial_directory_path)
        self.insert_directory_level_aggregates(
            {
                "file_wise_thresholds": NumberAggregate(),
            }
        )

    @override
    def initialize_file_level_aggregates(self, file_path) -> None:
        super().initialize_file_level_aggregates(file_path)
        self.insert_file_level_aggregates(
            {
                "global_max_jump": None,
                "all_field_bubble_means": [],
                "all_field_bubble_means_std": [],
            }
        )

    @override
    def update_field_level_aggregates_on_processed_field_detection(
        self, field: Field, field_detection: BubblesFieldDetection
    ) -> None:
        super().update_field_level_aggregates_on_processed_field_detection(
            field, field_detection
        )
        field_bubble_means = field_detection.field_bubble_means

        field_bubble_means_std = FieldStdMeanValue(field_bubble_means, field)

        self.insert_field_level_aggregates(
            {
                # Note: "field" key is injected from parent
                "field_bubble_means": field_bubble_means,
                "field_bubble_means_std": field_bubble_means_std,
            }
        )

    @override
    def update_file_level_aggregates_on_processed_field_detection(
        self,
        field: Field,
        field_detection: BubblesFieldDetection,
        field_level_aggregates,
    ) -> None:
        super().update_file_level_aggregates_on_processed_field_detection(
            field, field_detection, field_level_aggregates
        )

        field_bubble_means = field_level_aggregates["field_bubble_means"]
        field_bubble_means_std = field_level_aggregates["field_bubble_means_std"]

        self.file_level_aggregates["all_field_bubble_means"].extend(field_bubble_means)
        self.file_level_aggregates["all_field_bubble_means_std"].append(
            field_bubble_means_std
        )
        # fields count++ for field_detection_type(self) and bubble_field_type

        # TODO: ...
