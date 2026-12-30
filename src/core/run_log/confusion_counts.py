# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Counts of fields and bubbles inside the confusion zone, per sheet and per folder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.run_log.kinds import KIND_FILE_INTERPRETATION, STATUS_FINISHED

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BUBBLES_INTERPRETATION_KIND = f"{KIND_FILE_INTERPRETATION}.bubbles_threshold"


def _empty_counts() -> dict[str, int]:
    return {"fields_total": 0, "fields_confused": 0, "bubbles_confused": 0}


def _confusion_flags(event: Mapping[str, object]) -> list[bool] | None:
    """Per-bubble flags of a finished bubbles interpretation, or None if it has none."""
    attrs = event.get("attrs")
    if (
        event.get("kind") != BUBBLES_INTERPRETATION_KIND
        or event.get("status") != STATUS_FINISHED
        or not event.get("field_id")
        or not isinstance(attrs, dict)
    ):
        return None
    bubble_items = attrs.get("bubble_items")
    if not isinstance(bubble_items, list) or not bubble_items:
        return None
    flags = [
        item.get("in_confusion_zone") for item in bubble_items if isinstance(item, dict)
    ]
    if not flags or any(not isinstance(flag, bool) for flag in flags):
        return None
    return [bool(flag) for flag in flags]


def project_confusion_counts(
    events: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Fields interpreted, fields with a confused bubble, and confused bubbles.

    Only fields whose interpretation carries ``in_confusion_zone`` are counted.
    """
    folder = _empty_counts()
    sheets: dict[str, dict[str, int]] = {}
    for event in events:
        flags = _confusion_flags(event)
        if flags is None:
            continue
        sheet = sheets.setdefault(str(event.get("sheet_id", "")), _empty_counts())
        confused_bubbles = sum(flags)
        for counts in (folder, sheet):
            counts["fields_total"] += 1
            counts["fields_confused"] += 1 if confused_bubbles else 0
            counts["bubbles_confused"] += confused_bubbles
    return {"folder": folder, "sheets": sheets}
