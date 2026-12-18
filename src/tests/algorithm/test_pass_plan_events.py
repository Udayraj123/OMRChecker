# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""PassPlan event phases on the template runner (produce vs interpret)."""

from __future__ import annotations

from src.algorithm.template.detection.schedule.pass_plan import (
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_PRODUCE,
    PHASE_REDUCE,
)
from src.algorithm.template.detection.template_file_runner import (
    _kind_has_phase,
)
from src.processors.constants import FieldDetectionType


def test_kind_phase_helpers_match_pass_plans() -> None:
    assert _kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_DETECT)
    assert _kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_REDUCE)
    assert _kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_INTERPRET)
    assert not _kind_has_phase(FieldDetectionType.BUBBLES_THRESHOLD, PHASE_PRODUCE)

    assert _kind_has_phase(FieldDetectionType.OCR, PHASE_PRODUCE)
    assert not _kind_has_phase(FieldDetectionType.OCR, PHASE_DETECT)
    assert not _kind_has_phase(FieldDetectionType.OCR, PHASE_INTERPRET)

    assert _kind_has_phase(FieldDetectionType.BARCODE_QR, PHASE_PRODUCE)
    assert not _kind_has_phase(FieldDetectionType.BARCODE_QR, PHASE_INTERPRET)
