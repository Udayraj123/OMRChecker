# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field-type signal adapters for run-event attrs (factory / replay)."""

from __future__ import annotations

# Side-effect registrations.
from src.algorithm.template.detection.signals import bubbles as _bubbles
from src.algorithm.template.detection.signals import text as _text
from src.algorithm.template.detection.signals.contract import (
    detection_signal_attrs,
    interpretation_signal_attrs,
    reduce_signal_attrs,
    register_signal_adapter,
    signal_adapter_for,
)

del _bubbles, _text

__all__ = [
    "detection_signal_attrs",
    "interpretation_signal_attrs",
    "reduce_signal_attrs",
    "register_signal_adapter",
    "signal_adapter_for",
]
