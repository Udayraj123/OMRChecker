# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import TYPE_CHECKING, override

from src.algorithm.template.detection.base.common_pass import FilePassAggregates
from src.algorithm.template.detection.base.metrics import FieldTypeMetrics
from src.utils.stats import StatsByLabel

if TYPE_CHECKING:
    from src.algorithm.template.detection.base.interpretation import FieldInterpretation
    from src.algorithm.template.layout.field.base import Field


def apply_multi_mark_flags(
    read_response_flags: dict, field: Field, *, is_multi_marked: bool
) -> None:
    if not is_multi_marked:
        return
    read_response_flags["is_multi_marked"] = True
    read_response_flags["multi_marked_fields"].append(field)
    if not field.field_block.allow_multi_marked:
        read_response_flags["is_identifier_multi_marked"] = True


class FieldTypeInterpretationPass(FilePassAggregates):
    """Implements interpretation pass for field types, managing the interpretation-related aggregates."""

    def __init__(self, tuning_config, field_detection_type) -> None:
        self.field_detection_type = field_detection_type
        self.field_type_metrics = FieldTypeMetrics()
        super().__init__(tuning_config)

    @abstractmethod
    def get_field_interpretation(
        self,
        field: Field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> FieldInterpretation:
        raise NotImplementedError

    @override
    def initialize_field_level_aggregates(self, field) -> None:
        super().initialize_field_level_aggregates(field)
        self.merge_field_level_aggregates(
            {
                "field_level_confidence_metrics": {},
            }
        )

    @override
    def initialize_file_level_aggregates(
        self,
        file_path,
        _field_detection_type_wise_detection_aggregates,
        _field_label_wise_detection_aggregates,
    ) -> None:
        super().initialize_file_level_aggregates(file_path)
        self.merge_file_level_aggregates(
            {
                "confidence_metrics_for_file": {},
                "field_id_to_interpretation": {},
            }
        )

    def run_field_level_interpretation(self, field, file_level_detection_aggregates):
        file_level_interpretation_aggregates = self.get_file_level_aggregates()
        field_interpretation = self.get_field_interpretation(
            field,
            file_level_detection_aggregates,
            file_level_interpretation_aggregates,
        )
        if self.tuning_config.outputs.show_confidence_metrics:
            field_interpretation.merge_field_level_confidence_metrics(
                self.field_type_metrics.calculate_field_confidence_metrics(
                    field_interpretation, self.tuning_config
                )
            )

        # update_aggregates_on_processed_field_interpretation
        self.update_field_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation
        )
        field_level_aggregates = self.get_field_level_aggregates()
        self.update_file_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation, field_level_aggregates
        )
        self.update_directory_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation, field_level_aggregates
        )

        return field_interpretation

    def update_field_level_aggregates_on_processed_field_interpretation(
        self, field: Field, field_interpretation: FieldInterpretation
    ) -> None:
        self.merge_field_level_aggregates(
            {
                "field_level_confidence_metrics": field_interpretation.get_field_level_confidence_metrics(),
            }
        )
        super().update_field_level_aggregates_on_processed_field(field)

    def update_file_level_aggregates_on_processed_field_interpretation(
        self,
        field: Field,
        field_interpretation: FieldInterpretation,
        field_level_aggregates,
    ) -> None:
        self.file_level_aggregates["confidence_metrics_for_file"][field.field_label] = (
            field_interpretation.get_field_level_confidence_metrics()
        )

        self.file_level_aggregates["field_id_to_interpretation"][field.id] = (
            field_interpretation
        )

        super().update_file_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )

    def update_directory_level_aggregates_on_processed_field_interpretation(
        self,
        field: Field,
        _field_interpretation: FieldInterpretation,
        field_level_aggregates,
    ) -> None:
        super().update_directory_level_aggregates_on_processed_field(
            field, field_level_aggregates
        )


class TemplateInterpretationPass(FilePassAggregates):
    @override
    def initialize_file_level_aggregates(
        self,
        file_path,
        all_field_detection_types,
        _field_detection_type_wise_detection_aggregates,
        _field_label_wise_detection_aggregates,
    ) -> None:
        super().initialize_file_level_aggregates(file_path)
        self.merge_file_level_aggregates(
            {
                "confidence_metrics_for_file": {},
                "field_id_to_interpretation": {},
                "files_by_label_count": StatsByLabel("processed", "multi_marked"),
                "read_response_flags": {
                    "is_multi_marked": False,
                    "multi_marked_fields": [],
                    "is_identifier_multi_marked": False,
                },
                "field_detection_type_wise_aggregates": {
                    key: {"fields_count": StatsByLabel("processed")}
                    for key in all_field_detection_types
                },
            }
        )

    @override
    def initialize_directory_level_aggregates(
        self, initial_directory_path, all_field_detection_types
    ) -> None:
        super().initialize_directory_level_aggregates(initial_directory_path)
        self.merge_directory_level_aggregates(
            {
                "files_by_label_count": StatsByLabel("processed", "multi_marked"),
                "field_detection_type_wise_aggregates": {
                    key: {"fields_count": StatsByLabel("processed")}
                    for key in all_field_detection_types
                },
            }
        )

    def run_field_level_interpretation(
        self,
        field,
        field_interpretation,
        field_type_runner_field_level_aggregates,
        current_omr_response,
    ):
        # update_aggregates_on_processed_field_interpretation
        # TODO: see if detection also needs this arg (field_type_runner_field_level_aggregates)
        self.update_field_level_aggregates_on_processed_field_interpretation(
            current_omr_response,
            field,
            field_interpretation,
            field_type_runner_field_level_aggregates,
        )
        template_field_level_aggregates = self.get_field_level_aggregates()

        self.update_file_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation, template_field_level_aggregates
        )
        self.update_directory_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation, template_field_level_aggregates
        )

    def update_field_level_aggregates_on_processed_field_interpretation(
        self,
        _current_omr_response,
        field: Field,
        _field_interpretation: FieldInterpretation,
        field_type_runner_field_level_aggregates,
    ) -> None:
        read_response_flags = self.file_level_aggregates["read_response_flags"]

        apply_multi_mark_flags(
            read_response_flags,
            field,
            is_multi_marked=field_type_runner_field_level_aggregates["is_multi_marked"],
        )

        # TODO: is there a better way for this?
        self.merge_field_level_aggregates(
            {"from_field_type_runner": field_type_runner_field_level_aggregates}
        )
        super().update_field_level_aggregates_on_processed_field(field)
        # TODO: support for more validations here?

    def update_file_level_aggregates_on_processed_field_interpretation(
        self,
        field: Field,
        field_interpretation: FieldInterpretation,
        template_field_level_aggregates,
    ) -> None:
        super().update_file_level_aggregates_on_processed_field(
            field, template_field_level_aggregates
        )

        self.file_level_aggregates["field_id_to_interpretation"][field.id] = (
            field_interpretation
        )

        self.file_level_aggregates["confidence_metrics_for_file"][field.field_label] = (
            field_interpretation.get_field_level_confidence_metrics()
        )

    def update_directory_level_aggregates_on_processed_field_interpretation(
        self, field: Field, _field_interpretation, template_field_level_aggregates
    ) -> None:
        super().update_directory_level_aggregates_on_processed_field(
            field, template_field_level_aggregates
        )
        field_detection_type = field.field_detection_type

        field_detection_type_wise_aggregates = self.directory_level_aggregates[
            "field_detection_type_wise_aggregates"
        ][field_detection_type]
        # Update the processed field count for that runner
        field_detection_type_wise_aggregates["fields_count"].push("processed")

    # TODO: check if passing runners is really needed or not here (can move inside field_detection_type_file_runner?) -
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
            ] = field_detection_type_file_runner.get_file_level_interpretation_aggregates()

        # Update read_response_flags
        read_response_flags = self.file_level_aggregates["read_response_flags"]

        if read_response_flags["is_multi_marked"]:
            self.directory_level_aggregates["files_by_label_count"].push("multi_marked")
