# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.utils.debug_images import DebugImages

if TYPE_CHECKING:
    from pathlib import Path

    from dotmap import DotMap


class SheetTimeoutError(Exception):
    """The sheet ran past its deadline; raised between pipeline stages."""


@dataclass
class SheetContext:
    """Per-sheet state passed down the pipeline instead of stored on shared objects."""

    file_path: Path
    debug_images: DebugImages
    deadline: float | None = None  # time.monotonic() value

    @classmethod
    def create_for_file(
        cls, file_path: Path, tuning_config: DotMap, deadline: float | None = None
    ) -> SheetContext:
        return cls(file_path, DebugImages(tuning_config), deadline)

    def validate_deadline(self, stage: str) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            msg = f"Deadline passed before {stage} of '{self.file_path}'"
            raise SheetTimeoutError(msg)
