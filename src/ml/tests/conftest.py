# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from src.ml.sample_sheets import AlignedSheet, load_aligned_sheets

MOBILE_CAMERA_SAMPLE = Path("samples/1-mobile-camera")
SMALL_SHEET_SAMPLE = Path("samples/community/Antibodyy")


@pytest.fixture(scope="module")
def mobile_camera_sheet() -> AlignedSheet:
    (sheet,) = load_aligned_sheets(MOBILE_CAMERA_SAMPLE)
    return sheet


@pytest.fixture(scope="module")
def small_sheet() -> AlignedSheet:
    (sheet,) = load_aligned_sheets(SMALL_SHEET_SAMPLE)
    return sheet
