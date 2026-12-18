# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.common_pass import FilePassAggregates
from src.utils.stats import StatsByLabel

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.detection import FieldDetection
    from src.algorithm.template.layout.field.base import Field


class FieldTypeDetectionPass(FilePassAggregates):
    """FieldTypeDetectionPass implements detection pass for specific field types, managing the detection-related aggregates.".

    It is responsible for executing detection logic on the image from the field information.
    It does not determine the actual field values, that is left to the interpretation pass
    which can make use of aggregate data collected during the detection pass.
    """

    def __init__(self, tuning_config, field_detection_type) -> None:
        self.field_detection_type = field_detection_type
        super().__init__(tuning_config)

    @abstractmethod
    def get_field_detection(
        self, field: Field, gray_image, colored_image
    ) -> FieldDetection:
        raise NotImplementedError

    def update_aggregates_on_processed_field_detection(
        self, field: Field, field_detection: FieldDetection
    ) -> None:
        self.update_field_level_aggregates_on_processed_field_detection(
            field, field_detection
        )

        field_level_aggregates = self.get_field_level_aggregates()

        self.update_file_level_aggregates_on_processed_field_detection(
            field, field_detection, field_level_aggregates
        )

        self.update_directory_level_aggregates_on_processed_field_detection(
            field, field_detection, field_level_aggregates
        )

    def update_field_level_aggregates_on_processed_field_detection(
        self, field, _field_detection
    ) -> None:
        super().update_field_level_aggregates_on_processed_field(field)

    def update_file_level_aggregates_on_processed_field_detection(
        self, field, _field_detection, field_level_aggregates
    ) -> None:
        super().update_file_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )
        # detection confidence metrics?

    def update_directory_level_aggregates_on_processed_field_detection(
        self, field, _field_detection, field_level_aggregates
    ) -> None:
        super().update_directory_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )
        # (if needed) update_directory_level_aggregates_on_processed_field


class TemplateDetectionPass(FilePassAggregates):
    @override
    def initialize_directory_level_aggregates(
        self, initial_directory_path, all_field_detection_types
    ) -> None:
        super().initialize_directory_level_aggregates(initial_directory_path)
        self.insert_directory_level_aggregates(
            {
                "files_by_label_count": StatsByLabel("processed", "multi_marked"),
                "field_detection_type_wise_aggregates": {
                    key: {"fields_count": StatsByLabel("processed")}
                    for key in all_field_detection_types
                },
            }
        )

    @override
    def initialize_file_level_aggregates(
        self, file_path, all_field_detection_types
    ) -> None:
        super().initialize_file_level_aggregates(file_path)
        self.insert_file_level_aggregates(
            {
                "field_detection_type_wise_aggregates": {
                    key: {"fields_count": StatsByLabel("processed")}
                    for key in all_field_detection_types
                },
            }
        )

    def update_aggregates_on_processed_field_detection(
        self, field: Field, field_detection: FieldDetection
    ) -> None:
        self.update_field_level_aggregates_on_processed_field_detection(
            field, field_detection
        )

        # TODO: can we move this getter to parent class?
        field_level_aggregates = self.get_field_level_aggregates()

        self.update_file_level_aggregates_on_processed_field_detection(
            field, field_detection, field_level_aggregates
        )
        self.update_directory_level_aggregates_on_processed_field_detection(
            field, field_detection, field_level_aggregates
        )

    def update_field_level_aggregates_on_processed_field_detection(
        self, field, _field_detection
    ) -> None:
        super().update_field_level_aggregates_on_processed_field(field)

    def update_file_level_aggregates_on_processed_field_detection(
        self, field, _field_detection, field_level_aggregates
    ) -> None:
        super().update_file_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )
        # detection confidence metrics?

    def update_directory_level_aggregates_on_processed_field_detection(
        self, field: Field, _field_detection, field_level_aggregates
    ) -> None:
        super().update_directory_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )
        field_detection_type = field.field_detection_type

        field_detection_type_wise_aggregates = self.directory_level_aggregates[
            "field_detection_type_wise_aggregates"
        ][field_detection_type]
        # Update the processed field count for that runner
        field_detection_type_wise_aggregates["fields_count"].push("processed")

    # TODO: check if passing runners is really needed or not here -
    @override
    def update_aggregates_on_processed_file(
        self, file_path, field_detection_type_file_runners
    ) -> None:
        super().update_aggregates_on_processed_file(file_path)

        field_detection_type_wise_aggregates = self.file_level_aggregates[
            "field_detection_type_wise_aggregates"
        ]
        for (
            field_detection_type_file_runner
        ) in field_detection_type_file_runners.values():
            field_detection_type_wise_aggregates[
                field_detection_type_file_runner.field_detection_type
            ] = field_detection_type_file_runner.get_file_level_detection_aggregates()

        # TODO: uncomment if needed for directory level graphs
