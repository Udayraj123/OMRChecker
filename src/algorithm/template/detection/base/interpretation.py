# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from abc import abstractmethod
from typing import Never

from src.algorithm.template.detection.base.detection import (
    TextDetection,
)
from src.algorithm.template.layout.field.base import Field


class BaseInterpretation:
    def __init__(self, text_detection: TextDetection) -> None:
        self.text_detection = text_detection
        self.is_attempted = text_detection is not None
        self.detected_text = text_detection.detected_text if self.is_attempted else ""

    def get_value(self):
        return self.detected_text


class FieldInterpretation:
    def __init__(
        self,
        tuning_config,
        field: Field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> None:
        self.tuning_config = tuning_config
        self.field = field
        self.is_attempted = None
        self.empty_value = field.empty_value
        self.field_level_confidence_metrics = {}
        # To be updated by child classes
        self.interpretations: list[BaseInterpretation] = []
        # TODO: make get_drawing_instance fetch singleton classes?
        self.drawing = self.get_drawing_instance()

        self.run_interpretation(
            field, file_level_detection_aggregates, file_level_interpretation_aggregates
        )

    @abstractmethod
    def get_drawing_instance(self) -> Never:
        raise NotImplementedError

    @abstractmethod
    def run_interpretation(
        self,
        field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> Never:
        raise NotImplementedError

    @abstractmethod
    def get_field_interpretation_string(self) -> str:
        raise NotImplementedError

    def to_json(self) -> dict:
        return {
            "field_label": self.field.field_label,
            "interpretation": self.get_field_interpretation_string(),
        }

    def get_field_level_confidence_metrics(self):
        return self.field_level_confidence_metrics

    def insert_field_level_confidence_metrics(
        self, next_field_level_confidence_metrics
    ) -> None:
        self.field_level_confidence_metrics = {
            **self.field_level_confidence_metrics,
            **next_field_level_confidence_metrics,
        }
