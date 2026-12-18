# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, ClassVar, override

from src.algorithm.template.detection.base.detection_pass import FieldTypeDetectionPass

if TYPE_CHECKING:
    from src.algorithm.template.detection.text_field.detection import TextFieldDetection
    from src.algorithm.template.layout.field.base import Field
    from src.algorithm.template.layout.field.text_field import TextField


class TextDetectionPass(FieldTypeDetectionPass):
    field_detection_class: ClassVar[type[TextFieldDetection]]

    # Note: This is used by parent to generate the detection
    @override
    def get_field_detection(
        self, field: TextField, gray_image, colored_image
    ) -> TextFieldDetection:
        return self.field_detection_class(field, gray_image, colored_image)

    @override
    def update_field_level_aggregates_on_processed_field_detection(
        self, field: Field, field_detection: TextFieldDetection
    ) -> None:
        super().update_field_level_aggregates_on_processed_field_detection(
            field, field_detection
        )
        self.insert_field_level_aggregates({"detections": field_detection.detections})
