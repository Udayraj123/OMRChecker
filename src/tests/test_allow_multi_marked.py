# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field-block allowMultiMarked drives identifier multi-mark bucketing."""

from __future__ import annotations

from src.algorithm.template.detection.base.interpretation_pass import (
    apply_multi_mark_flags,
)
from src.algorithm.template.layout.field_block.base import FieldBlock
from src.processors.constants import FieldDetectionType


def _int_block(**overrides) -> FieldBlock:
    return FieldBlock(
        "Roll",
        {
            "fieldDetectionType": FieldDetectionType.BUBBLES_THRESHOLD,
            "origin": [0, 0],
            "bubbleFieldType": "QTYPE_INT",
            "bubblesGap": 10,
            "labelsGap": 10,
            "fieldLabels": ["r1"],
            "bubbleDimensions": [10, 10],
            "bubbleValues": ["0", "1"],
            "direction": "vertical",
            **overrides,
        },
        field_blocks_offset=[0, 0],
    )


def test_field_block_defaults_allow_multi_marked() -> None:
    assert _int_block().allow_multi_marked is True


def test_field_block_allow_multi_marked_false() -> None:
    assert _int_block(allowMultiMarked=False).allow_multi_marked is False


def test_identifier_multi_marked_flag_set_when_disallowed() -> None:
    field = _int_block(allowMultiMarked=False).fields[0]
    flags = {
        "is_multi_marked": False,
        "multi_marked_fields": [],
        "is_identifier_multi_marked": False,
    }
    apply_multi_mark_flags(flags, field, is_multi_marked=True)
    assert flags["is_identifier_multi_marked"] is True
    assert flags["multi_marked_fields"] == [field]


def test_allowed_multi_mark_does_not_set_identifier_flag() -> None:
    field = _int_block().fields[0]
    flags = {
        "is_multi_marked": False,
        "multi_marked_fields": [],
        "is_identifier_multi_marked": False,
    }
    apply_multi_mark_flags(flags, field, is_multi_marked=True)
    assert flags["is_multi_marked"] is True
    assert flags["is_identifier_multi_marked"] is False
