# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""BlockShiftEstimator: SIFT / null / oracle behind one zone→shift seam."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from dotmap import DotMap

from src.algorithm.template.alignment.alignment_zone import (
    AlignmentZone,
    extract_alignment_zone,
    zone_from_field_block_geometry,
)
from src.algorithm.template.alignment.block_shift_estimator import (
    BlockShiftEstimateRequest,
    NullBlockShiftEstimator,
    OracleBlockShiftEstimator,
    SiftBlockShiftEstimator,
    apply_estimated_block_shifts,
    resolve_block_shift_estimator,
)
from src.algorithm.template.template import Template
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.image import ImageUtils
from src.utils.sheet_context import SheetContext

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")


def _scan_box(shifts: list[int] | None = None) -> SimpleNamespace:
    return SimpleNamespace(shifts=list(shifts or [0, 0]))


def _field_block(
    *,
    max_displacement: int = 5,
    origin: tuple[int, int] = (10, 10),
    dims: tuple[int, int] = (20, 20),
) -> SimpleNamespace:
    return SimpleNamespace(
        name="block",
        alignment={"maxDisplacement": max_displacement},
        bounding_box_origin=list(origin),
        bounding_box_dimensions=list(dims),
        origin=list(origin),
        fields=[SimpleNamespace(scan_boxes=[_scan_box(), _scan_box()])],
        shifts=[0, 0],
        to_json=dict,
    )


def _quiet_config() -> DotMap:
    return DotMap({"outputs": {"show_image_level": 0}}, _dynamic=False)


def test_null_estimator_returns_zero_shift() -> None:
    request = BlockShiftEstimateRequest(
        field_block=_field_block(),
        page_zone_gray=np.zeros((10, 10), dtype=np.uint8),
        reference_zone_gray=np.zeros((10, 10), dtype=np.uint8),
        max_displacement=5,
        margins={"left": 1, "top": 1, "right": 1, "bottom": 1},
        config=_quiet_config(),
    )
    shifts = NullBlockShiftEstimator().estimate_block_shift(request)
    np.testing.assert_array_equal(shifts, [0, 0])


def test_oracle_estimator_writes_known_shift_onto_scan_boxes() -> None:
    field_block = _field_block()
    request = BlockShiftEstimateRequest(
        field_block=field_block,
        page_zone_gray=np.zeros((10, 10), dtype=np.uint8),
        reference_zone_gray=np.zeros((10, 10), dtype=np.uint8),
        max_displacement=5,
        margins={"left": 1, "top": 1, "right": 1, "bottom": 1},
        config=_quiet_config(),
    )

    shifts = OracleBlockShiftEstimator(shift_xy=(4, -3)).estimate_block_shift(request)

    np.testing.assert_array_equal(shifts, [4, -3])
    assert field_block.fields[0].scan_boxes[0].shifts == [4, -3]
    assert field_block.fields[0].scan_boxes[1].shifts == [4, -3]


def test_apply_estimated_block_shifts_skips_zero_max_displacement() -> None:
    active = _field_block(max_displacement=5, origin=(8, 8), dims=(6, 6))
    skipped = _field_block(max_displacement=0, origin=(30, 30), dims=(4, 4))
    template = SimpleNamespace(
        field_blocks=[skipped, active],
        alignment={
            "margins": {"left": 1, "top": 1, "right": 1, "bottom": 1},
            "maxDisplacement": 5,
            "gray_alignment_image": np.zeros((40, 40), dtype=np.uint8),
            "colored_alignment_image": None,
        },
        template_dimensions=(40, 40),
    )
    page = np.zeros((40, 40), dtype=np.uint8)

    apply_estimated_block_shifts(
        page,
        None,
        template,  # type: ignore[arg-type]
        _quiet_config(),
        estimator=OracleBlockShiftEstimator(shift_xy=(2, 1)),
    )

    assert skipped.fields[0].scan_boxes[0].shifts == [0, 0]
    assert active.fields[0].scan_boxes[0].shifts == [2, 1]


def test_resolve_defaults_to_sift_when_alignment_image_present() -> None:
    template = SimpleNamespace(
        alignment={"gray_alignment_image": np.zeros((4, 4), dtype=np.uint8)}
    )
    estimator = resolve_block_shift_estimator(template)
    assert isinstance(estimator, SiftBlockShiftEstimator)


def test_resolve_defaults_to_null_without_alignment_image() -> None:
    template = SimpleNamespace(alignment={})
    estimator = resolve_block_shift_estimator(template)
    assert isinstance(estimator, NullBlockShiftEstimator)


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "reference.png").is_file(),
    reason="alignment sample missing",
)
def test_sift_estimator_runs_on_alignment_sample_zone() -> None:
    template = Template(ALIGNMENT_SAMPLE / "template.json", CONFIG_DEFAULTS)
    page_path = ALIGNMENT_SAMPLE / "omr-1.png"
    page_gray, colored = ImageUtils.read_image_util(page_path, template.tuning_config)
    page_gray, colored, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(page_path, template.tuning_config),
        page_gray,
        colored,
    )
    reference = file_template.alignment["gray_alignment_image"]
    page_gray, reference, colored = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_gray, reference, colored
    )
    field_block = file_template.field_blocks[0]
    margins = field_block.alignment.get("margins", file_template.alignment["margins"])
    max_displacement = int(
        field_block.alignment.get(
            "maxDisplacement", file_template.alignment["maxDisplacement"]
        )
    )
    zone = zone_from_field_block_geometry(
        field_block.bounding_box_origin,
        field_block.bounding_box_dimensions,
        margins,
    )
    assert isinstance(zone, AlignmentZone)
    shifts = SiftBlockShiftEstimator().estimate_block_shift(
        BlockShiftEstimateRequest(
            field_block=field_block,
            page_zone_gray=extract_alignment_zone(page_gray, zone),
            reference_zone_gray=extract_alignment_zone(reference, zone),
            max_displacement=max_displacement,
            margins=margins,
            config=file_template.tuning_config,
        )
    )
    assert len(shifts) == 2
