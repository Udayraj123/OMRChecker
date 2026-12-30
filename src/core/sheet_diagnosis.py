# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from src.processors.exceptions import SheetDetectionError
    from src.utils.sheet_context import SheetTimeoutError


@dataclass(frozen=True)
class SheetDiagnosis:
    """Stable, machine-readable explanation of a sheet processing failure."""

    stage: str
    code: str
    message: str
    suggested_actions: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-compatible representation for HTTP and editor clients."""
        return {
            "stage": self.stage,
            "code": self.code,
            "message": self.message,
            "suggested_actions": list(self.suggested_actions),
            "details": dict(self.details),
        }

    @classmethod
    def parse_json(cls, value: dict[str, Any]) -> Self:
        """Reconstruct a diagnosis from its JSON representation."""
        return cls(
            stage=value["stage"],
            code=value["code"],
            message=value["message"],
            suggested_actions=list(value.get("suggested_actions", [])),
            details=dict(value.get("details", {})),
        )


def build_detection_diagnosis(error: SheetDetectionError) -> SheetDiagnosis:
    """Convert rich and legacy preprocessor errors to the stable public contract."""
    suggested_actions = error.suggested_actions or [
        "Set outputs.show_image_level to 4 to inspect preprocessing",
        "Review the failing preProcessor options in template.json",
    ]
    return SheetDiagnosis(
        stage=error.stage,
        code=error.code,
        message=str(error),
        suggested_actions=suggested_actions,
        details=error.details,
    )


def build_image_read_diagnosis(error: OSError) -> SheetDiagnosis:
    """Describe an image that exists but OpenCV cannot read."""
    return SheetDiagnosis(
        stage="io",
        code="IMAGE_READ_FAILED",
        message=str(error),
        suggested_actions=[
            "Upload a supported, non-empty image or single-page PDF",
            "Re-export the image as JPEG or PNG and try again",
        ],
    )


def build_timeout_diagnosis(error: SheetTimeoutError) -> SheetDiagnosis:
    """Describe a sheet deadline failure for HTTP clients."""
    return SheetDiagnosis(
        stage="processing",
        code="PROCESSING_TIMEOUT",
        message=str(error),
        suggested_actions=[
            "Retry with a smaller template processingImageShape",
            "Reduce expensive preProcessors or OCR fields",
        ],
    )
