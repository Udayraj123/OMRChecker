# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""PassPlan event phases on the template runner (produce vs interpret)."""

from __future__ import annotations

from src.algorithm.template.detection.file_run_trace import (
    kind_has_phase,
)
from src.algorithm.template.detection.schedule.pass_plan import (
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_PRODUCE,
    PHASE_REDUCE,
)
from src.processors.constants import FieldDetectionType


def test_kind_phase_helpers_match_pass_plans() -> None:
    assert kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_DETECT)
    assert kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_REDUCE)
    assert kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_INTERPRET)
    assert not kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_PRODUCE)

    assert kind_has_phase(FieldDetectionType.OCR, PHASE_PRODUCE)
    assert not kind_has_phase(FieldDetectionType.OCR, PHASE_DETECT)
    assert not kind_has_phase(FieldDetectionType.OCR, PHASE_INTERPRET)

    assert kind_has_phase(FieldDetectionType.BARCODE_QR, PHASE_PRODUCE)
    assert not kind_has_phase(FieldDetectionType.BARCODE_QR, PHASE_INTERPRET)
