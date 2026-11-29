# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Checked-sheet drawing shared by the directory CLI and the HTTP adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.algorithm.template.layout.template_drawing import TemplateDrawing
from src.utils import constants
from src.utils.watermark import apply_text_watermark

if TYPE_CHECKING:
    from cv2.typing import MatLike

    from src.core.processed_sheet import ProcessedSheet


def draw_checked_images(
    processed: ProcessedSheet, output_mode: str
) -> tuple[MatLike | None, MatLike | None]:
    """Marked sheet and its color copy, before the watermark saved beside results."""
    if processed.gray_image is None:
        return None, None
    if output_mode == constants.OUTPUT_MODES.MODERATION:
        return processed.gray_image, processed.colored_image
    return TemplateDrawing(processed.template).draw_template_layout(
        processed.gray_image,
        processed.colored_image,
        processed.template.tuning_config,
        processed.field_id_to_interpretation,
        evaluation_meta=processed.result.evaluation_meta,
        evaluation_config_for_response=processed.evaluation_config_for_response,
    )


def apply_checked_watermark(image: MatLike, processed: ProcessedSheet) -> MatLike:
    """Apply the same watermark the CLI writes onto CheckedOMRs files."""
    return apply_text_watermark(
        image,
        processed.template.tuning_config.outputs.get("watermark"),
        field_values=processed.result.response,
    )
