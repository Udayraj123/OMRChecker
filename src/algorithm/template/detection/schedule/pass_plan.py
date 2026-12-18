# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""PassPlan registry: required waves per field detection type.

Bubbles: detect -> file-threshold reduce (barrier) -> interpret.
Text (OCR / barcode): one produce wave that yields the value.
Optional analytics waves are declared later and never block answers.

Port scope: plain strings, lists, and frozen dataclasses only (no DotMap).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.checked_access import contains, require_index, require_key, set_key

PHASE_DETECT = "detect"
PHASE_REDUCE = "reduce"
PHASE_INTERPRET = "interpret"
PHASE_PRODUCE = "produce"
PHASE_ANALYTICS = "analytics"

KIND_BUBBLES_THRESHOLD = "BUBBLES_THRESHOLD"
KIND_OCR = "OCR"
KIND_BARCODE_QR = "BARCODE_QR"

_KNOWN_KINDS = [
    KIND_BUBBLES_THRESHOLD,
    KIND_OCR,
    KIND_BARCODE_QR,
]


@dataclass(frozen=True)
class PassWave:
    phase: str
    barrier: bool
    required: bool = True


@dataclass(frozen=True)
class PassPlan:
    field_detection_type: str
    waves: list[PassWave]


# Positional bools: python2ts does not map keyword arguments.
_BUBBLES_PLAN = PassPlan(
    KIND_BUBBLES_THRESHOLD,
    [
        PassWave(PHASE_DETECT, False, True),  # noqa: FBT003
        PassWave(PHASE_REDUCE, True, True),  # noqa: FBT003
        PassWave(PHASE_INTERPRET, False, True),  # noqa: FBT003
    ],
)

_TEXT_PLAN = PassPlan(
    KIND_OCR,
    [PassWave(PHASE_PRODUCE, False, True)],  # noqa: FBT003
)

_BARCODE_PLAN = PassPlan(
    KIND_BARCODE_QR,
    [PassWave(PHASE_PRODUCE, False, True)],  # noqa: FBT003
)

PASS_PLANS: dict[str, PassPlan] = {}
set_key(PASS_PLANS, KIND_BUBBLES_THRESHOLD, _BUBBLES_PLAN)
set_key(PASS_PLANS, KIND_OCR, _TEXT_PLAN)
set_key(PASS_PLANS, KIND_BARCODE_QR, _BARCODE_PLAN)

_FILE_PHASE_ORDER = [
    PHASE_DETECT,
    PHASE_PRODUCE,
    PHASE_REDUCE,
    PHASE_INTERPRET,
    PHASE_ANALYTICS,
]


def pass_plan_for(field_detection_type: str) -> PassPlan:
    if not contains(field_detection_type, _KNOWN_KINDS):
        msg = f"unknown field detection type: {field_detection_type}"
        raise KeyError(msg)
    return require_key(PASS_PLANS, field_detection_type)


def _find_wave(waves: list[PassWave], phase: str) -> PassWave | None:
    for wave in waves:
        if wave.phase == phase:
            return wave
    return None


def _upsert_wave(waves: list[PassWave], wave: PassWave) -> list[PassWave]:
    """Insert wave, or OR barrier/required into the existing same-phase entry."""
    existing = _find_wave(waves, wave.phase)
    if existing is None:
        return [*waves, wave]
    return [
        PassWave(
            wave.phase,
            existing.barrier is True or wave.barrier is True,
            existing.required is True or wave.required is True,
        )
        if item.phase == wave.phase
        else item
        for item in waves
    ]


def _merge_waves(waves: list[PassWave]) -> list[PassWave]:
    """Fold upsert over waves (port-safe; no loop-assigned accumulator)."""
    if len(waves) == 0:
        return []
    head = require_index(waves, 0)
    rest = [require_index(waves, index) for index in range(1, len(waves))]
    return _upsert_wave(_merge_waves(rest), head)


def _order_waves(merged: list[PassWave], phase_order: list[str]) -> list[PassWave]:
    """Keep merged waves that appear in phase_order, in that order."""
    if len(phase_order) == 0:
        return []
    head = require_index(phase_order, 0)
    rest = [require_index(phase_order, index) for index in range(1, len(phase_order))]
    found = _find_wave(merged, head)
    ordered_rest = _order_waves(merged, rest)
    if found is None:
        return ordered_rest
    return [found, *ordered_rest]


def file_wave_schedule(field_detection_types: list[str]) -> list[PassWave]:
    """Merge per-kind plans into one ordered file schedule (barriers preserved)."""
    flat = [
        wave
        for field_detection_type in field_detection_types
        for wave in pass_plan_for(field_detection_type).waves
    ]
    # Fold direction does not matter: upsert ORs flags, then _order_waves sorts.
    return _order_waves(_merge_waves(flat), [*_FILE_PHASE_ORDER])
