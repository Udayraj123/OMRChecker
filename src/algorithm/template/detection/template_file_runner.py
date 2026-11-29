# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, override

from src.algorithm.template.detection.barcode.estimate import BarcodeRunEstimate
from src.algorithm.template.detection.barcode.file_runner import BarcodeFileRunner
from src.algorithm.template.detection.barcode.metrics import BarcodeMetrics
from src.algorithm.template.detection.base.detection_pass import TemplateDetectionPass
from src.algorithm.template.detection.base.file_runner import (
    FieldTypeFileLevelRunner,
    FileLevelRunner,
)
from src.algorithm.template.detection.base.interpretation_pass import (
    TemplateInterpretationPass,
)
from src.algorithm.template.detection.base.metrics import (
    FieldTypeMetrics,
    merge_image_metrics_sections,
)
from src.algorithm.template.detection.bubbles_threshold.estimate import (
    BubblesThresholdRunEstimate,
)
from src.algorithm.template.detection.bubbles_threshold.file_runner import (
    BubblesThresholdFileRunner,
)
from src.algorithm.template.detection.bubbles_threshold.metrics import (
    BubblesThresholdMetrics,
)
from src.algorithm.template.detection.ocr.estimate import OCRRunEstimate
from src.algorithm.template.detection.ocr.file_runner import OCRFileRunner
from src.algorithm.template.detection.ocr.metrics import OCRMetrics
from src.algorithm.template.layout.field.bubble_field import BubbleField
from src.algorithm.template.layout.field.text_field import TextField
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER, FieldDetectionType

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.algorithm.template.detection.base.estimate import FieldTypeRunEstimate
    from src.algorithm.template.layout.field.base import Field


@dataclass(frozen=True)
class FieldReaderSpec:
    """Everything the pipeline needs to run one field detection type."""

    field_class: type[Field]
    file_runner: Callable[[Any], FieldTypeFileLevelRunner]
    run_estimate: type[FieldTypeRunEstimate]
    metrics: type[FieldTypeMetrics]


class TemplateFileRunner(
    FileLevelRunner[TemplateDetectionPass, TemplateInterpretationPass]
):
    """Template File Runner.

    It is responsible for running the file level detection and interpretation steps.
    It maintains own template level runners as well as all the field detection type level runners.
    We create one instance of TemplateFileRunner per Template - thus it is reused for all images mapped to that Template.
    Note: a Template may get reused for multiple directories(in nested case).
    """

    field_readers: ClassVar[dict[str, FieldReaderSpec]] = {
        FieldDetectionType.BUBBLES_THRESHOLD: FieldReaderSpec(
            field_class=BubbleField,
            file_runner=BubblesThresholdFileRunner,
            run_estimate=BubblesThresholdRunEstimate,
            metrics=BubblesThresholdMetrics,
        ),
        FieldDetectionType.OCR: FieldReaderSpec(
            field_class=TextField,
            file_runner=OCRFileRunner,
            run_estimate=OCRRunEstimate,
            metrics=OCRMetrics,
        ),
        FieldDetectionType.BARCODE_QR: FieldReaderSpec(
            field_class=TextField,
            file_runner=BarcodeFileRunner,
            run_estimate=BarcodeRunEstimate,
            metrics=BarcodeMetrics,
        ),
    }

    def __init__(self, template) -> None:
        self.template = template
        tuning_config = template.tuning_config
        detection_pass = TemplateDetectionPass(tuning_config)
        interpretation_pass = TemplateInterpretationPass(tuning_config)
        super().__init__(tuning_config, detection_pass, interpretation_pass)
        self.initialize_field_file_runners(template)
        self.initialize_directory_level_aggregates(template)

    def initialize_field_file_runners(self, template) -> None:
        self.all_fields: list[Field] = template.all_fields
        self.all_field_detection_types = self.template.all_field_detection_types

        # Create instances of all required field type processors
        self.field_detection_type_file_runners = {
            field_detection_type: self.get_field_detection_type_file_runner(
                field_detection_type
            )
            for field_detection_type in self.all_field_detection_types
        }

    def get_field_detection_type_file_runner(
        self, field_detection_type
    ) -> FieldTypeFileLevelRunner:
        reader = self.field_readers[field_detection_type]
        field_detection_type_file_runner = reader.file_runner(self.tuning_config)
        field_detection_type_file_runner.attach_field_type_metrics(reader.metrics())
        return field_detection_type_file_runner

    def read_omr_and_update_metrics(self, file_path, gray_image, colored_image):
        # First pass to compute aggregates like global threshold

        # populate detections
        self.run_file_level_detection(file_path, gray_image, colored_image)

        # populate interpretations
        return self.run_file_level_interpretation(file_path, gray_image, colored_image)

    # FieldTypeFileLevelRunner::run_field_level_detection
    def run_file_level_detection(self, file_path, gray_image, colored_image) -> None:
        self.initialize_file_level_detection_aggregates(file_path)

        # Perform detection step for each field
        # TODO: see where the conditional sets logic can fit in this loop (or at a wrapper level?)
        for field in self.all_fields:
            self.run_field_level_detection(field, gray_image, colored_image)

        self.update_detection_aggregates_on_processed_file(file_path)

    def run_field_level_detection(
        self, field: Field, gray_image, colored_image
    ) -> None:
        self.detection_pass.initialize_field_level_aggregates(field)

        field_detection_type_file_runner = self.field_detection_type_file_runners[
            field.field_detection_type
        ]

        field_detection = field_detection_type_file_runner.run_field_level_detection(
            field, gray_image, colored_image
        )

        self.detection_pass.update_aggregates_on_processed_field_detection(
            field, field_detection
        )

    # Overrides
    @override
    def initialize_directory_level_aggregates(self, template) -> None:
        initial_directory_path = template.path.parent

        self.detection_pass.initialize_directory_level_aggregates(
            initial_directory_path, self.all_field_detection_types
        )
        self.interpretation_pass.initialize_directory_level_aggregates(
            initial_directory_path, self.all_field_detection_types
        )

        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_directory_level_aggregates(
                initial_directory_path
            )

    def initialize_file_level_detection_aggregates(self, file_path) -> None:
        self.detection_pass.initialize_file_level_aggregates(
            file_path, self.all_field_detection_types
        )

        # Setup field type wise metrics
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_file_level_detection_aggregates(
                file_path
            )

    @override
    def update_detection_aggregates_on_processed_file(self, file_path) -> None:
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.update_detection_aggregates_on_processed_file(
                file_path
            )

        # Note: we update file level after field levels are updated
        self.detection_pass.update_aggregates_on_processed_file(
            file_path, self.field_detection_type_file_runners
        )

    def run_file_level_interpretation(self, file_path, _gray_image, _colored_image):
        self.initialize_file_level_interpretation_aggregates(file_path)

        current_omr_response = {}
        # Perform interpretation step for each field
        for field in self.all_fields:
            # Intentional arg mutation
            self.run_field_level_interpretation(field, current_omr_response)

        self.update_interpretation_aggregates_on_processed_file(file_path)

        return current_omr_response

    def run_field_level_interpretation(self, field, current_omr_response) -> None:
        self.interpretation_pass.initialize_field_level_aggregates(field)

        field_detection_type_file_runner = self.field_detection_type_file_runners[
            field.field_detection_type
        ]

        field_interpretation = (
            field_detection_type_file_runner.run_field_level_interpretation(field)
        )

        field_type_runner_field_level_aggregates = (
            field_detection_type_file_runner.get_field_level_interpretation_aggregates()
        )
        self.interpretation_pass.run_field_level_interpretation(
            field,
            field_interpretation,
            field_type_runner_field_level_aggregates,
            current_omr_response,
        )

        current_omr_response[field.field_label] = (
            field_interpretation.get_field_interpretation_string()
        )

    # This overrides parent definition -
    def initialize_file_level_interpretation_aggregates(self, file_path) -> None:
        # Note: Interpretation loop needs access to the file level detection aggregates
        all_file_level_detection_aggregates = (
            self.detection_pass.directory_level_aggregates["file_wise_aggregates"][
                file_path
            ]
        )

        field_detection_type_wise_detection_aggregates = (
            all_file_level_detection_aggregates["field_detection_type_wise_aggregates"]
        )
        field_label_wise_detection_aggregates = all_file_level_detection_aggregates[
            "field_label_wise_aggregates"
        ]

        self.interpretation_pass.initialize_file_level_aggregates(
            file_path,
            self.all_field_detection_types,
            field_detection_type_wise_detection_aggregates,
            field_label_wise_detection_aggregates,
        )

        # Setup field type wise metrics
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.initialize_file_level_interpretation_aggregates(
                file_path,
                field_detection_type_wise_detection_aggregates,
                field_label_wise_detection_aggregates,
            )

    @override
    def update_interpretation_aggregates_on_processed_file(self, file_path) -> None:
        for (
            field_detection_type_file_runner
        ) in self.field_detection_type_file_runners.values():
            field_detection_type_file_runner.update_interpretation_aggregates_on_processed_file(
                file_path
            )

        # Note: we update file level after field levels are updated
        self.interpretation_pass.update_aggregates_on_processed_file(
            file_path, self.field_detection_type_file_runners
        )

    def get_image_metrics_for_file(self, file_path, field_id_to_interpretation) -> dict:
        template_file_level_aggregates = (
            self.get_directory_level_interpretation_aggregates()[
                "file_wise_aggregates"
            ][file_path]
        )
        field_detection_type_wise_aggregates = template_file_level_aggregates[
            "field_detection_type_wise_aggregates"
        ]
        image_metrics_sections = [
            self.field_detection_type_file_runners[
                field_detection_type
            ].get_image_metrics_section(
                field_detection_type_wise_aggregates[field_detection_type]
            )
            for field_detection_type in FIELD_DETECTION_TYPES_IN_ORDER
            if field_detection_type in self.field_detection_type_file_runners
        ]
        return {
            "is_multi_marked": template_file_level_aggregates["read_response_flags"][
                "is_multi_marked"
            ],
            "field_id_to_interpretation": field_id_to_interpretation,
            **merge_image_metrics_sections(image_metrics_sections),
        }
