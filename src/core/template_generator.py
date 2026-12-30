# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Build a starter template.json from question count / bubble type."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.schemas.defaults.template import TEMPLATE_DEFAULTS
from src.utils.constants import BUILTIN_BUBBLE_FIELD_TYPES
from src.utils.exceptions import InputConfigurationError

CUSTOM_BUBBLE_PREFIX = "CUSTOM_"


def _require_positive(name: str, value: int) -> None:
    if value < 1:
        msg = f"{name} must be >= 1, got {value}"
        raise InputConfigurationError(msg)


def _as_int_pair(value: object, fallback: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return fallback
    return int(value[0]), int(value[1])


def generate_bubble_template_from_body(body: dict[str, Any]) -> dict[str, Any]:
    """HTTP/JSON adapter over generate_bubble_template."""
    return generate_bubble_template(
        template_dimensions=_as_int_pair(
            body.get("templateDimensions", body.get("pageDimensions")),
            (1200, 1600),
        ),
        processing_image_shape=_as_int_pair(
            body.get("processingImageShape"),
            tuple(TEMPLATE_DEFAULTS["processingImageShape"]),
        ),
        bubble_field_type=str(body.get("bubbleFieldType", "QTYPE_MCQ4")),
        question_count=int(body.get("questionCount", 20)),
        questions_per_column=int(body.get("questionsPerColumn", 10)),
        origin=_as_int_pair(body.get("origin"), (100, 120)),
        bubbles_gap=float(body.get("bubblesGap", 50)),
        labels_gap=float(body.get("labelsGap", 50)),
        bubble_dimensions=_as_int_pair(body.get("bubbleDimensions"), (40, 40)),
        column_gap=int(body.get("columnGap", 280)),
        empty_value=str(body.get("emptyValue", TEMPLATE_DEFAULTS["emptyValue"])),
    )


def generate_bubble_template(  # noqa: PLR0913
    *,
    template_dimensions: tuple[int, int] = (1200, 1600),
    processing_image_shape: tuple[int, int] | None = None,
    bubble_field_type: str = "QTYPE_MCQ4",
    question_count: int = 20,
    questions_per_column: int = 10,
    origin: tuple[int, int] = (100, 120),
    bubbles_gap: float = 50,
    labels_gap: float = 50,
    bubble_dimensions: tuple[int, int] = (40, 40),
    column_gap: int = 280,
    empty_value: str = "",
) -> dict[str, Any]:
    """Return a production-schema template with one or more MCQ field blocks."""
    _require_positive("question_count", question_count)
    _require_positive("questions_per_column", questions_per_column)
    if (
        bubble_field_type not in BUILTIN_BUBBLE_FIELD_TYPES
        and not bubble_field_type.startswith(CUSTOM_BUBBLE_PREFIX)
    ):
        msg = (
            f"Unknown bubbleFieldType '{bubble_field_type}'. "
            f"Use a builtin ({', '.join(BUILTIN_BUBBLE_FIELD_TYPES)}) "
            f"or a {CUSTOM_BUBBLE_PREFIX}* type."
        )
        raise InputConfigurationError(msg)

    processing_shape = processing_image_shape or tuple(
        TEMPLATE_DEFAULTS["processingImageShape"]
    )
    field_blocks: dict[str, Any] = {}
    for column_index, first_question_index in enumerate(
        range(0, question_count, questions_per_column)
    ):
        block_question_count = min(
            questions_per_column, question_count - first_question_index
        )
        field_blocks[f"MCQ_col{column_index + 1}"] = {
            "fieldDetectionType": "BUBBLES_THRESHOLD",
            "origin": [origin[0] + column_index * column_gap, origin[1]],
            "bubbleFieldType": bubble_field_type,
            "bubblesGap": bubbles_gap,
            "labelsGap": labels_gap,
            "bubbleDimensions": list(bubble_dimensions),
            "fieldLabels": [
                f"q{i}"
                for i in range(
                    first_question_index + 1,
                    first_question_index + 1 + block_question_count,
                )
            ],
            "emptyValue": empty_value,
        }

    return {
        "templateDimensions": list(template_dimensions),
        "processingImageShape": list(processing_shape),
        "bubbleDimensions": list(bubble_dimensions),
        "preProcessors": deepcopy(TEMPLATE_DEFAULTS["preProcessors"]),
        "fieldBlocks": field_blocks,
        "customLabels": deepcopy(TEMPLATE_DEFAULTS["customLabels"]),
        "outputColumns": deepcopy(TEMPLATE_DEFAULTS["outputColumns"]),
    }
