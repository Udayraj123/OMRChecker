# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.core.sheet_diagnosis import SheetDiagnosis


@dataclass(frozen=True)
class SheetResult:
    """Typed result of processing one OMR sheet image."""

    file_id: str
    response: Mapping[str, Any]
    raw_response: Mapping[str, Any]
    score: float | None = None
    is_multi_marked: bool = False
    is_identifier_multi_marked: bool = False
    error_code: int | None = None
    artifact_paths: Mapping[str, str] = field(default_factory=dict)
    evaluation_meta: Any | None = None
    diagnosis: SheetDiagnosis | None = None
