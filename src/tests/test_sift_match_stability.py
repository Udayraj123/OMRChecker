# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""SIFT match ordering is stable across repeated calls."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
from dotmap import DotMap

from src.algorithm.template.alignment.sift_matcher import SiftMatcher
from src.schemas.defaults import CONFIG_DEFAULTS

MARKER_SHEET = Path("samples/2-omr-marker/ScanBatch1/camscanner-1.jpg")


def test_sift_match_order_is_stable_across_calls() -> None:
    gray = cv2.imread(str(MARKER_SHEET), cv2.IMREAD_GRAYSCALE)
    assert gray is not None
    height, width = gray.shape
    alignment = cv2.resize(
        gray[height // 10 : height - height // 10, width // 10 : width - width // 10],
        (width, height),
    )
    config = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()))
    first = SiftMatcher.get_matches("block", gray.copy(), alignment.copy(), 40, config)
    second = SiftMatcher.get_matches("block", gray.copy(), alignment.copy(), 40, config)
    assert first == second
