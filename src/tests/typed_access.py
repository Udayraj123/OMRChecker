# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Narrow ``object``-typed values (run events, attrs) so tests can index them."""

from __future__ import annotations

from typing import Any


def as_dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict), f"expected dict, got {type(value).__name__}"
    return value


def as_list(value: object) -> list[Any]:
    assert isinstance(value, list), f"expected list, got {type(value).__name__}"
    return value
