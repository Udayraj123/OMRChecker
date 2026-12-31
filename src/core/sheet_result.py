# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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
    overlay: Sequence[Mapping[str, Any]] | None = None

    def to_json(self) -> dict[str, Any]:
        """Shared serialize path for HTTP, CLI adapters, and the browser port/PWA."""
        return {
            "file_id": self.file_id,
            "response": dict(self.response),
            "raw_response": dict(self.raw_response),
            "score": self.score,
            "is_multi_marked": self.is_multi_marked,
            "is_identifier_multi_marked": self.is_identifier_multi_marked,
            "error_code": self.error_code,
            "key_present": self.evaluation_meta is not None,
            "evaluation_meta": self.evaluation_meta,
            "overlay": None
            if self.overlay is None
            else [dict(item) for item in self.overlay],
            "diagnosis": (None if self.diagnosis is None else self.diagnosis.to_json()),
        }
