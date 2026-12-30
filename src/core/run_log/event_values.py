# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Typed reads of numeric values from run-event dicts, whose values are ``object``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


def int_value(value: object, default: int = 0) -> int:
    """``value`` as an int, or ``default`` when it is not numeric."""
    if isinstance(value, bool | int | float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def float_value(value: object, default: float = 0.0) -> float:
    """``value`` as a float, or ``default`` when it is not numeric."""
    if isinstance(value, bool | int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def event_seq(event: Mapping[str, object]) -> int:
    """The event's ``seq`` (0 when absent)."""
    return int_value(event.get("seq"))
