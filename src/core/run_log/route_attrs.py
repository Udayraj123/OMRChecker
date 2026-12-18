# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Compact attrs for ``omr.file.process.routed`` / sink located (factory3d chutes)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.core.processed_sheet import ProcessedSheet
    from src.core.sheet_diagnosis import SheetDiagnosis

# Keep diagnosis text short so ndjson stays scrub-friendly.
_MESSAGE_MAX = 160


def _json_safe_details(details: dict[str, Any]) -> dict[str, object]:
    safe: dict[str, object] = {}
    for key, value in details.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[str(key)] = value
        elif (
            isinstance(value, (list, tuple))
            and len(value) <= 8
            and all(
                isinstance(item, (str, int, float, bool)) or item is None
                for item in value
            )
        ):
            safe[str(key)] = list(value)
    return safe


def diagnosis_route_fields(diagnosis: SheetDiagnosis | None) -> dict[str, object]:
    """Flatten SheetDiagnosis into routed attrs (omit when None)."""
    if diagnosis is None:
        return {}
    message = str(diagnosis.message or "")
    if len(message) > _MESSAGE_MAX:
        message = message[: _MESSAGE_MAX - 1] + "…"
    fields: dict[str, object] = {
        "diagnosis_stage": diagnosis.stage,
        "diagnosis_code": diagnosis.code,
        "diagnosis_message": message,
    }
    details = _json_safe_details(dict(diagnosis.details or {}))
    if details:
        fields["diagnosis_details"] = details
    actions = list(diagnosis.suggested_actions or [])[:3]
    if actions:
        fields["suggested_actions"] = [str(action) for action in actions]
    return fields


def _multi_marked_field_ids(field_id_to_interpretation: object) -> list[str]:
    """Field ids flagged multi-marked (capped for ndjson size)."""
    if not isinstance(field_id_to_interpretation, dict):
        return []
    ids: list[str] = []
    for field_id, interpretation in field_id_to_interpretation.items():
        if getattr(interpretation, "is_multi_marked", False):
            ids.append(str(field_id))
        if len(ids) >= 24:
            break
    return ids


def route_attrs_for_processed(
    processed: ProcessedSheet,
    destination: str,
) -> dict[str, object]:
    """Build chute attrs from a finished ProcessedSheet."""
    result = processed.result
    attrs: dict[str, object] = {
        "destination": destination,
        "is_multi_marked": bool(result.is_multi_marked),
        "is_identifier_multi_marked": bool(result.is_identifier_multi_marked),
    }
    if result.error_code is not None:
        attrs["error_code"] = int(result.error_code)
    attrs.update(diagnosis_route_fields(result.diagnosis))
    multi_ids = _multi_marked_field_ids(
        getattr(processed, "field_id_to_interpretation", None)
    )
    if multi_ids:
        attrs["multi_marked_field_ids"] = multi_ids
    if destination == "Errors":
        attrs["route_reason"] = str(
            attrs.get("diagnosis_code") or attrs.get("error_code") or "error"
        )
    elif destination == "MultiMarked":
        attrs["route_reason"] = (
            "identifier_multi_marked"
            if result.is_identifier_multi_marked
            else "multi_marked"
        )
    else:
        attrs["route_reason"] = "ok"
    return attrs


def route_attrs_for_unhandled_exception(
    *,
    exc_type: str | None = None,
) -> dict[str, object]:
    """Attrs when mark_sheet_finished is called from an unexpected raise."""
    attrs: dict[str, object] = {
        "destination": "Errors",
        "route_reason": "unhandled_exception",
        "diagnosis_code": "UNHANDLED_EXCEPTION",
        "diagnosis_stage": "processing",
        "is_multi_marked": False,
        "is_identifier_multi_marked": False,
    }
    if exc_type:
        attrs["exception_type"] = exc_type
    return attrs
