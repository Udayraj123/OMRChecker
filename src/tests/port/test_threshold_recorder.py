# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The recorder and the TS replay must skip the same image-valued functions."""

from __future__ import annotations

import re

from src.tests.port.threshold_recorder import (
    MAT_VALUED_FUNCTIONS,
    TS_REPLAY_CORE,
    _manifest_targets,
)


def _ts_mat_valued_functions() -> set[str]:
    source = TS_REPLAY_CORE.read_text(encoding="utf-8")
    start = source.index("export const MAT_VALUED_FUNCTIONS")
    block = source[start : source.index("]);", start)]
    return set(re.findall(r'"(\w+)"', block))


def test_recorder_skips_exactly_the_ts_mat_valued_functions() -> None:
    assert _ts_mat_valued_functions() == set(MAT_VALUED_FUNCTIONS)


def test_recorder_targets_leave_out_image_valued_functions() -> None:
    targets = _manifest_targets()
    assert not (set(targets) & MAT_VALUED_FUNCTIONS)
    assert "classify_bubble" in targets
