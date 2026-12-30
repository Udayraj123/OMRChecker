# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.algorithm.template.template import Template
    from src.core.sheet_result import SheetResult


@dataclass
class ProcessedSheet:
    """Per-file runtime bundle: typed result plus images for directory finalize."""

    result: SheetResult
    template: Template
    gray_image: Any | None
    colored_image: Any | None
    field_id_to_interpretation: Any
    evaluation_config_for_response: Any | None = None
    field_events: list[dict[str, object]] | None = None
