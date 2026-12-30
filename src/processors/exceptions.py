# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Any


class SheetDetectionError(Exception):
    """A preprocessor could not locate the page, markers or reference in this image."""

    def __init__(
        self,
        message: str,
        *,
        stage: str = "preprocess",
        code: str = "DETECTION_FAILED",
        suggested_actions: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.code = code
        self.suggested_actions = list(suggested_actions or [])
        self.details = dict(details or {})
