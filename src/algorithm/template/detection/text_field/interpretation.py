# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, ClassVar, override

from src.algorithm.template.detection.base.interpretation import (
    BaseInterpretation,
    FieldInterpretation,
)
from src.utils.logger import logger

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field


class TextInterpretation(BaseInterpretation):
    pass


class TextFieldInterpretation(FieldInterpretation):
    detection_label: ClassVar[str]

    def __init__(
        self,
        tuning_config,
        field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> None:
        self.interpretations: list[TextInterpretation] = []
        super().__init__(
            tuning_config,
            field,
            file_level_detection_aggregates,
            file_level_interpretation_aggregates,
        )

    def get_marked_values(self) -> list[str]:
        return [
            interpretation.get_detected_text()
            for interpretation in self.interpretations
            if interpretation.is_attempted
        ]

    @override
    def get_field_interpretation_string(self):
        marked_values = self.get_marked_values()
        if len(marked_values) == 0:
            return self.empty_value
        return "".join(marked_values)

    @override
    def run_interpretation(
        self,
        field: Field,
        file_level_detection_aggregates,
        _file_level_interpretation_aggregates,
    ) -> None:
        field_level_detection_aggregates = file_level_detection_aggregates[
            "field_label_wise_aggregates"
        ][field.field_label]
        self.interpretations = [
            TextInterpretation(detection)
            for detection in field_level_detection_aggregates["detections"]
        ]
        if len(self.interpretations) == 0:
            logger.warning(
                f"No {self.detection_label} detection for field: {self.field.id}"
            )

        marked_values = self.get_marked_values()
        self.is_attempted = len(marked_values) > 0
        self.is_multi_marked = len(marked_values) > 1
