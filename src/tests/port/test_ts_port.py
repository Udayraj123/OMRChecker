# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from src.tests.port.regenerate_fixtures import ensure_fixtures

TS_ROOT = Path(__file__).resolve().parents[3] / "ts"


def _require_node_toolchain() -> str:
    npm = shutil.which("npm")
    node = shutil.which("node")
    if node is None or npm is None or not (TS_ROOT / "node_modules").is_dir():
        pytest.skip("node/npm or ts/node_modules missing; run `npm ci` in ts/")
    return npm


def test_generated_thresholds_are_current() -> None:
    _require_node_toolchain()
    result = subprocess.run(
        ["node", "scripts/generate.mjs", "--check"],  # noqa: S607
        cwd=TS_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ts_replay_matches_python_recordings() -> None:
    npm = _require_node_toolchain()
    ensure_fixtures()
    result = subprocess.run(  # noqa: S603
        [npm, "test"],
        cwd=TS_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# SIFT_create is intentionally skipped (see skipped in ts/opencv_calls.json):
# opencv-js 5.0.0-release.1 lacks it and FeatureBasedAlignment is out of port scope.
def test_opencv_js_exposes_every_required_call() -> None:
    _require_node_toolchain()
    result = subprocess.run(
        ["node", "scripts/opencv_coverage.mjs"],  # noqa: S607
        cwd=TS_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
