# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Coarse factory3d plant bays from event kinds (decision 24).

Belt order: ingress → ``pp.*`` → split → kind bays → collector → evaluate →
chutes.

The split node sends one copy of the sheet to each kind bay (``track.bubbles`` /
``track.ocr`` / ``track.barcode``), which own detection and interpretation; ``collector`` is the merge node before scoring. Parent ``read_image`` /
``preprocessing`` spans do not move the sheet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.core.run_log.kinds import (
    KIND_FILE_PREPROCESSING,
    KIND_FILE_READ_IMAGE,
    KIND_FILE_TEMPLATE_ALIGNMENT,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

# Exact kinds that must not relocate the sheet (nested work happens under pp.*).
_NO_MOVE_KINDS = frozenset({KIND_FILE_READ_IMAGE, KIND_FILE_PREPROCESSING})

TRACK_BUBBLES_DETECT: Final = "track.bubbles_detect"
TRACK_BUBBLES_INTERPRET: Final = "track.bubbles_interpret"
TRACK_OCR: Final = "track.ocr"
TRACK_BARCODE: Final = "track.barcode"
SPLIT_BAY: Final = "split"
COLLECTOR_BAY: Final = "collector"

# ``located`` junctions of the per-kind sheet copies: the split node sends one to
# each entry bay, and a copy moves on to its next bay when that stage begins.
SPLIT_COPY_JUNCTION: Final = "split_copy"
COPY_ADVANCE_JUNCTION: Final = "copy_advance"

KIND_TRACK_IDS: Final[tuple[str, ...]] = (
    TRACK_BUBBLES_DETECT,
    TRACK_BUBBLES_INTERPRET,
    TRACK_OCR,
    TRACK_BARCODE,
)
# Bays that receive a copy from the split; the rest are reached by advancing.
SPLIT_ENTRY_TRACK_IDS: Final[tuple[str, ...]] = (
    TRACK_BUBBLES_DETECT,
    TRACK_OCR,
    TRACK_BARCODE,
)
# Bay a copy moves to next; bays absent here hand over to the collector.
NEXT_TRACK_AFTER: Final[dict[str, str]] = {
    TRACK_BUBBLES_DETECT: TRACK_BUBBLES_INTERPRET,
}


def track_for_kind(kind: str) -> str | None:
    """Return the kind bay that works ``kind`` (bubbles split by phase), or None."""
    if ".bubbles_threshold" in kind or ".bubbles." in kind:
        if kind.startswith("omr.file.interpretation"):
            return TRACK_BUBBLES_INTERPRET
        return TRACK_BUBBLES_DETECT
    if ".ocr" in kind:
        return TRACK_OCR
    if ".barcode" in kind:
        return TRACK_BARCODE
    return None


def bay_for_kind(kind: str) -> str | None:
    """Return the coarse plant bay for ``kind``, or ``None`` if it should not move."""
    bay: str | None
    if kind in _NO_MOVE_KINDS:
        bay = None
    elif kind.startswith("omr.file.preprocessor."):
        suffix = kind.removeprefix("omr.file.preprocessor.").split(".", 1)[0]
        bay = f"pp.{suffix}"
    elif kind == KIND_FILE_TEMPLATE_ALIGNMENT:
        bay = SPLIT_BAY
    elif kind.startswith("omr.file.detection"):
        bay = track_for_kind(kind) or SPLIT_BAY
    elif kind.startswith("omr.file.interpretation"):
        # The sheet-level parent merges; every kind (the bubble threshold
        # calculation included) is worked in its own bay.
        bay = (
            COLLECTOR_BAY
            if kind == "omr.file.interpretation"
            else track_for_kind(kind) or COLLECTOR_BAY
        )
    elif kind.startswith("omr.file.evaluation"):
        bay = "evaluate"
    else:
        bay = None
    return bay


def located_bay(event: Mapping[str, object]) -> str | None:
    """Bay id from a ``located`` event (``attrs.bay`` preferred)."""
    attrs = event.get("attrs")
    if isinstance(attrs, dict) and attrs.get("bay"):
        return str(attrs["bay"])
    return str(event["bay"]) if event.get("bay") else None


def is_copy_event(event: Mapping[str, object]) -> bool:
    """True for a ``located`` event that places or moves a copy of the sheet."""
    attrs = event.get("attrs")
    return isinstance(attrs, dict) and attrs.get("junction") in {
        SPLIT_COPY_JUNCTION,
        COPY_ADVANCE_JUNCTION,
    }


def routed_destination(event: Mapping[str, object]) -> str:
    destination = str(event.get("destination") or "")
    if destination:
        return destination
    attrs = event.get("attrs")
    if isinstance(attrs, dict):
        return str(attrs.get("destination") or "Results")
    return "Results"


def plant_bay_host_rules() -> dict[str, object]:
    """Declarative rules for offline hosts (factory3d playground)."""
    return {
        "version": 6,
        "no_move_kinds": sorted(_NO_MOVE_KINDS),
        "preprocessor_prefix": "omr.file.preprocessor.",
        "detect_exact": [KIND_FILE_TEMPLATE_ALIGNMENT],
        "detect_prefixes": ["omr.file.detection"],
        "interpret_prefixes": ["omr.file.interpretation"],
        "evaluate_prefixes": ["omr.file.evaluation"],
        "collector_bay": COLLECTOR_BAY,
        "kind_tracks": list(KIND_TRACK_IDS),
        "next_track_after": dict(NEXT_TRACK_AFTER),
        "stations": [
            "ingress",
            SPLIT_BAY,
            *KIND_TRACK_IDS,
            COLLECTOR_BAY,
            "evaluate",
            "Results",
            "MultiMarked",
            "Errors",
        ],
    }
