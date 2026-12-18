# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Coarse factory3d plant bays from event kinds (decision 24).

Belt order: ingress → ``pp.*`` → detect → kind tracks → collector → evaluate →
chutes.

Kind tracks (``track.bubbles`` / ``track.ocr`` / ``track.barcode``) fan out
after detect; ``collector`` is the merge node (formerly ``fields`` /
``answers`` / ``interpret``) before scoring. Parent ``read_image`` /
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

TRACK_BUBBLES: Final = "track.bubbles"
TRACK_OCR: Final = "track.ocr"
TRACK_BARCODE: Final = "track.barcode"
COLLECTOR_BAY: Final = "collector"
# Older traces / docs used ``fields``, ``answers``, or ``interpret``.
COLLECTOR_ALIASES: Final = frozenset(
    {COLLECTOR_BAY, "fields", "answers", "interpret"},
)
# Back-compat exports for callers still importing the old names.
FIELDS_BAY: Final = COLLECTOR_BAY
FIELDS_ALIASES: Final = COLLECTOR_ALIASES
ANSWERS_BAY: Final = COLLECTOR_BAY
ANSWERS_ALIASES: Final = COLLECTOR_ALIASES

KIND_TRACK_IDS: Final[tuple[str, ...]] = (
    TRACK_BUBBLES,
    TRACK_OCR,
    TRACK_BARCODE,
)


def track_for_kind(kind: str) -> str | None:
    """Return parallel track id for a detection/interpretation kind, or None."""
    if ".bubbles_threshold" in kind or ".bubbles." in kind:
        return TRACK_BUBBLES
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
    elif kind == KIND_FILE_TEMPLATE_ALIGNMENT or kind.startswith("omr.file.detection"):
        bay = "detect"
    elif kind.startswith("omr.file.interpretation"):
        # Sheet-level parent / threshold merge into collector; field leaves → tracks.
        if kind == "omr.file.interpretation" or "threshold_calculation" in kind:
            bay = COLLECTOR_BAY
        else:
            bay = track_for_kind(kind) or COLLECTOR_BAY
    elif kind.startswith(("omr.file.evaluation", "omr.file.output_generation")):
        bay = "evaluate"
    else:
        bay = None
    return bay


def located_bay(event: Mapping[str, object]) -> str | None:
    """Bay id from a ``located`` event (``attrs.bay`` preferred).

    Legacy collector aliases (``fields`` / ``answers`` / ``interpret``) normalize
    to ``collector`` so hosts match topology station ids.
    """
    attrs = event.get("attrs")
    raw: str | None = None
    if isinstance(attrs, dict) and attrs.get("bay"):
        raw = str(attrs["bay"])
    elif event.get("bay"):
        raw = str(event["bay"])
    return normalize_collector_bay(raw)


def normalize_collector_bay(bay: str | None) -> str | None:
    """Map legacy ``fields`` / ``answers`` / ``interpret`` onto ``collector``."""
    if bay is None:
        return None
    return COLLECTOR_BAY if bay in COLLECTOR_ALIASES else bay


def normalize_fields_bay(bay: str | None) -> str | None:
    """Alias of ``normalize_collector_bay`` (legacy name)."""
    return normalize_collector_bay(bay)


def normalize_answers_bay(bay: str | None) -> str | None:
    """Alias of ``normalize_collector_bay`` (legacy name)."""
    return normalize_collector_bay(bay)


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
    aliases = sorted(COLLECTOR_ALIASES)
    return {
        "version": 4,
        "no_move_kinds": sorted(_NO_MOVE_KINDS),
        "preprocessor_prefix": "omr.file.preprocessor.",
        "detect_exact": [KIND_FILE_TEMPLATE_ALIGNMENT],
        "detect_prefixes": ["omr.file.detection"],
        "interpret_prefixes": ["omr.file.interpretation"],
        "evaluate_prefixes": ["omr.file.evaluation", "omr.file.output_generation"],
        "collector_bay": COLLECTOR_BAY,
        "collector_aliases": aliases,
        # Legacy keys kept for older hosts.
        "fields_bay": COLLECTOR_BAY,
        "fields_aliases": aliases,
        "answers_bay": COLLECTOR_BAY,
        "answers_aliases": aliases,
        "kind_tracks": list(KIND_TRACK_IDS),
        "stations": [
            "ingress",
            "detect",
            *KIND_TRACK_IDS,
            COLLECTOR_BAY,
            "evaluate",
            "Results",
            "MultiMarked",
            "Errors",
        ],
    }
