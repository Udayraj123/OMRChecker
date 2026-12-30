# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, ClassVar, override

from src.algorithm.template.detection.base.interpretation_pass import (
    FieldTypeInterpretationPass,
)

if TYPE_CHECKING:
    from src.algorithm.template.detection.text_field.interpretation import (
        TextFieldInterpretation,
    )
    from src.algorithm.template.layout.field.base import Field


class TextInterpretationPass(FieldTypeInterpretationPass):
    field_interpretation_class: ClassVar[type[TextFieldInterpretation]]

    # Note: This is used by parent to generate the interpretation: detected string etc
    @override
    def get_field_interpretation(
        self,
        field: Field,
        file_level_detection_aggregates,
        file_level_interpretation_aggregates,
    ) -> TextFieldInterpretation:
        return self.field_interpretation_class(
            self.tuning_config,
            field,
            file_level_detection_aggregates,
            file_level_interpretation_aggregates,
        )

    @override
    def update_field_level_aggregates_on_processed_field_interpretation(
        self, field: Field, field_interpretation: TextFieldInterpretation
    ) -> None:
        super().update_field_level_aggregates_on_processed_field_interpretation(
            field, field_interpretation
        )
        self.merge_field_level_aggregates(
            {"is_multi_marked": field_interpretation.is_multi_marked}
        )
