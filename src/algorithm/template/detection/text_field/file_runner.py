# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, ClassVar

from src.algorithm.template.detection.base.file_runner import FieldTypeFileLevelRunner

if TYPE_CHECKING:
    from src.algorithm.template.detection.text_field.detection_pass import (
        TextDetectionPass,
    )
    from src.algorithm.template.detection.text_field.interpretation_pass import (
        TextInterpretationPass,
    )


class TextFileRunner(FieldTypeFileLevelRunner):
    field_detection_type: ClassVar[str]
    detection_pass_class: ClassVar[type[TextDetectionPass]]
    interpretation_pass_class: ClassVar[type[TextInterpretationPass]]

    def __init__(self, tuning_config) -> None:
        field_detection_type = self.field_detection_type
        super().__init__(
            tuning_config,
            field_detection_type,
            self.detection_pass_class(tuning_config, field_detection_type),
            self.interpretation_pass_class(tuning_config, field_detection_type),
        )
