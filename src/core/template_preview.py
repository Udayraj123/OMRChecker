# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Template-only operations shared by setLayout mode and the editor endpoints."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from src.algorithm.template.layout.template_drawing import TemplateDrawing
from src.algorithm.template.template import Template
from src.core.process_sheet import load_tuning_config, require_existing_file
from src.utils.image import ImageUtils
from src.utils.parsing import default_dump
from src.utils.sheet_context import SheetContext

if TYPE_CHECKING:
    from pathlib import Path

    from cv2.typing import MatLike


def load_template(
    template_json: Path | str, config_json: Path | str | None
) -> Template:
    """Builds the production Template: schema, layout and preprocessor assets."""
    return Template(
        require_existing_file(template_json, "template.json"),
        load_tuning_config(config_json, "default"),
    )


def get_template_layout(template: Template) -> dict[str, Any]:
    """Template dimensions, field blocks, fields and scan boxes as plain JSON."""
    return json.loads(json.dumps(template.template_layout, default=default_dump))


def draw_template_preview(template: Template, image_path: Path) -> MatLike:
    """Draws the unshifted layout on the preprocessed image, as setLayout mode shows it."""
    tuning_config = template.tuning_config
    gray_image, colored_image = ImageUtils.read_image_util(image_path, tuning_config)
    gray_image, colored_image, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(image_path, tuning_config),
        gray_image,
        colored_image,
    )
    gray_layout, colored_layout = TemplateDrawing(file_template).draw_template_layout(
        gray_image, colored_image, tuning_config, shifted=False, border=2
    )
    if tuning_config.outputs.colored_outputs_enabled:
        return colored_layout
    return gray_layout
