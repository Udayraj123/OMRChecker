# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.algorithm.template.detection.schedule.pass_plan import (
    KIND_BARCODE_QR,
    KIND_BUBBLES_THRESHOLD,
    KIND_OCR,
    PHASE_DETECT,
    PHASE_INTERPRET,
    PHASE_PRODUCE,
    PHASE_REDUCE,
    file_wave_schedule,
    pass_plan_for,
)


def test_bubbles_plan_is_detect_reduce_interpret() -> None:
    plan = pass_plan_for(KIND_BUBBLES_THRESHOLD)
    assert [wave.phase for wave in plan.waves] == [
        PHASE_DETECT,
        PHASE_REDUCE,
        PHASE_INTERPRET,
    ]
    assert plan.waves[1].barrier is True


def test_text_kinds_finish_in_one_produce_pass() -> None:
    for kind in (KIND_OCR, KIND_BARCODE_QR):
        plan = pass_plan_for(kind)
        assert [wave.phase for wave in plan.waves] == [PHASE_PRODUCE]
        assert plan.waves[0].barrier is False


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown"):
        pass_plan_for("not-a-real-kind")


def test_mixed_file_schedule_inserts_one_reduce_barrier() -> None:
    waves = file_wave_schedule([KIND_BUBBLES_THRESHOLD, KIND_OCR])
    assert [wave.phase for wave in waves] == [
        PHASE_DETECT,
        PHASE_PRODUCE,
        PHASE_REDUCE,
        PHASE_INTERPRET,
    ]
    assert waves[2].barrier is True


def test_text_only_file_schedule_has_no_reduce() -> None:
    waves = file_wave_schedule([KIND_OCR, KIND_BARCODE_QR])
    assert [wave.phase for wave in waves] == [PHASE_PRODUCE]
