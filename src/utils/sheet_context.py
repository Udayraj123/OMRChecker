# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.utils.debug_images import DebugImages
from src.utils.file import PathUtils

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
    sheet_id: str | None = None
    # Optional EventTrace from src.core.run_log.trace (set by process_sheet).
    event_trace: Any | None = None
    # Optional DetectRendezvous from src.core.run_log.detect_rendezvous.
    detect_rendezvous: Any | None = None
    detect_rendezvous_done: bool = False
    # When set, each preprocessor writes downsized pre/post JPEGs for factory3d.
    preprocessor_preview_dir: Path | None = None

    @classmethod
    def create_for_file(
        cls,
        file_path: Path,
        tuning_config: DotMap,
        deadline: float | None = None,
        *,
        sheet_id: str | None = None,
    ) -> SheetContext:
        resolved_id = sheet_id or str(
            PathUtils.remove_non_utf_characters(file_path.name)
        )
        return cls(file_path, DebugImages(tuning_config), deadline, resolved_id)

    def validate_deadline(self, stage: str) -> None:
        if self.deadline is not None and time.monotonic() > self.deadline:
            msg = f"Deadline passed before {stage} of '{self.file_path}'"
            raise SheetTimeoutError(msg)
