# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Structured detection overlay for detail UI (bubble marks + field readings)."""

from __future__ import annotations

from typing import Any, cast


def _bubble_overlay(bubble: object) -> dict[str, Any]:
    to_json = getattr(bubble, "to_json", None)
    overlay: dict[str, Any] = (
        dict(cast("dict[str, Any]", to_json())) if callable(to_json) else {}
    )
    scan_box = getattr(bubble, "item_reference", None)
    if scan_box is not None:
        origin = getattr(scan_box, "origin", None)
        dimensions = getattr(scan_box, "dimensions", None)
        if origin is not None:
            overlay["origin"] = [float(origin[0]), float(origin[1])]
        if dimensions is not None:
            overlay["dimensions"] = [float(dimensions[0]), float(dimensions[1])]
    return overlay


def overlay_from_interpretations(
    field_id_to_interpretation: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """JSON-ready field overlays from process_sheet interpretations."""
    if field_id_to_interpretation is None:
        return []
    field_overlays: list[dict[str, Any]] = []
    for field_id, interpretation in field_id_to_interpretation.items():
        to_json = getattr(interpretation, "to_json", None)
        field_overlay: dict[str, Any] = (
            dict(cast("dict[str, Any]", to_json()))
            if callable(to_json)
            else {"field_label": str(field_id)}
        )
        field_overlay["field_id"] = str(field_id)
        bubbles = getattr(interpretation, "bubble_interpretations", None)
        if bubbles is not None:
            field_overlay["bubble_interpretations"] = [
                _bubble_overlay(bubble) for bubble in bubbles
            ]
        field_overlays.append(field_overlay)
    return field_overlays
