# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-block minConfidence: hierarchical resolve + NCC gate for ML shifts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.alignment_zone import (
    resolve_block_min_confidence,
)
from src.algorithm.template.alignment.block_shift_estimator import (
    BlockShiftEstimateRequest,
    MlBlockShiftEstimator,
    write_shift_to_scan_boxes,
)
from src.ml.block_shift_confidence import block_shift_match_confidence
from src.ml.block_shift_training import translate_gray_crop

pytest.importorskip("torch")


def test_resolve_min_confidence_field_overrides_template_overrides_config() -> None:
    assert resolve_block_min_confidence({}, {}, 0.25) == pytest.approx(0.25)
    assert resolve_block_min_confidence(
        {}, {"minConfidence": 0.4}, 0.25
    ) == pytest.approx(0.4)
    assert resolve_block_min_confidence(
        {"minConfidence": 0.7}, {"minConfidence": 0.4}, 0.25
    ) == pytest.approx(0.7)


def test_match_confidence_high_when_page_matches_shifted_reference() -> None:
    reference = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    shift = (4, -3)
    page = translate_gray_crop(reference, shift)
    confidence = block_shift_match_confidence(page, reference, shift)
    assert confidence > 0.85


def test_match_confidence_low_for_unrelated_crops() -> None:
    page = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    reference = np.full((48, 48), 200, dtype=np.uint8)
    confidence = block_shift_match_confidence(page, reference, (5, 5))
    assert confidence < 0.5


def test_ml_estimator_rejects_shift_below_min_confidence(monkeypatch) -> None:
    field_block = SimpleNamespace(
        fields=[SimpleNamespace(scan_boxes=[SimpleNamespace(shifts=[0, 0])])]
    )
    page = np.zeros((32, 32), dtype=np.uint8)
    reference = np.zeros((32, 32), dtype=np.uint8)
    request = BlockShiftEstimateRequest(
        field_block=field_block,
        page_zone_gray=page,
        reference_zone_gray=reference,
        max_displacement=8,
        margins={"top": 0, "bottom": 0, "left": 0, "right": 0},
        config=DotMap({"outputs": {"show_image_level": 0}}, _dynamic=False),
        min_confidence=0.9,
    )

    class _StubModel:
        def eval(self) -> _StubModel:
            return self

        def __call__(self, _inputs: object) -> object:
            import torch  # noqa: PLC0415

            return torch.tensor([[0.5, -0.25]], dtype=torch.float32)

    monkeypatch.setattr(
        "src.ml.block_shift_confidence.block_shift_match_confidence",
        lambda *_args, **_kwargs: 0.1,
    )
    estimator = MlBlockShiftEstimator(
        cast("Any", _StubModel()), input_size=32, max_shift_px=8.0
    )
    shifts = estimator.estimate_block_shift(request)
    np.testing.assert_array_equal(shifts, [0, 0])
    assert field_block.fields[0].scan_boxes[0].shifts == [0, 0]


def test_write_shift_helper_round_trip() -> None:
    box = SimpleNamespace(shifts=[0, 0])
    field_block = SimpleNamespace(fields=[SimpleNamespace(scan_boxes=[box])])
    write_shift_to_scan_boxes(field_block, (3, -2))
    assert box.shifts == [3, -2]
