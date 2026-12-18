# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.bubbles_threshold.interpretation_pass import (
    DEFAULT_SHEET_THRESHOLDING,
    sheet_thresholding_from,
)
from src.schemas.defaults.config import CONFIG_DEFAULTS


def test_default_sheet_thresholding_matches_config_defaults() -> None:
    config_thresholding = dict(CONFIG_DEFAULTS.thresholding)
    resolved = sheet_thresholding_from(config_thresholding)
    assert resolved == DEFAULT_SHEET_THRESHOLDING
    assert (
        DEFAULT_SHEET_THRESHOLDING.min_gap_two_bubbles
        == config_thresholding["MIN_GAP_TWO_BUBBLES"]
    )
    assert (
        DEFAULT_SHEET_THRESHOLDING.global_page_threshold_std
        == config_thresholding["GLOBAL_PAGE_THRESHOLD_STD"]
    )


def test_sheet_thresholding_from_empty_mapping_uses_defaults() -> None:
    assert sheet_thresholding_from({}) == DEFAULT_SHEET_THRESHOLDING
