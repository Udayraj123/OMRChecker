# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The TS shim exports exactly the cv2 and numpy names the port conventions allow."""

from __future__ import annotations

import re
from pathlib import Path

from src.tests.architecture.port_conventions import (
    CV2_SHIM_CONSTANTS,
    CV2_SHIM_SURFACE,
    NUMPY_SHIM_SURFACE,
)

SHIM_FILE = (
    Path(__file__).resolve().parents[3] / "ts" / "src" / "runtime" / "cv2_shim.ts"
)
TYPE_ONLY_NAMES = frozenset({"ndarray"})
HELPER_NAMES = frozenset(
    {
        "bindOpenCv",
        "withScope",
        "toPointMat",
        "roi",
        "cloneMat",
        # Checked read of an OpenCV.js constant, used outside the shim (test_support, jpeg_gray).
        "openCvNumber",
        # Point conversions registered for src/utils/point_arrays.py (see REGISTERED_CALLS).
        "pointPairs",
        "intPairs",
        "float32Pairs",
    }
)


def _exports(source: str) -> set[str]:
    return set(
        re.findall(
            r"^export (?:function|const|let|type|interface) (\w+)", source, re.MULTILINE
        )
    )


def test_every_cv2_surface_name_is_exported_by_the_shim() -> None:
    exports = _exports(SHIM_FILE.read_text(encoding="utf-8"))
    missing = sorted((set(CV2_SHIM_SURFACE) | CV2_SHIM_CONSTANTS) - exports)
    assert not missing, f"surface names without a TS export: {missing}"


def test_every_numpy_surface_name_is_exported_by_the_shim() -> None:
    exports = _exports(SHIM_FILE.read_text(encoding="utf-8"))
    missing = sorted(set(NUMPY_SHIM_SURFACE) - exports - TYPE_ONLY_NAMES)
    assert not missing, f"numpy surface names without a TS export: {missing}"


def test_shim_exports_nothing_outside_the_surface() -> None:
    exports = _exports(SHIM_FILE.read_text(encoding="utf-8"))
    allowed = (
        set(CV2_SHIM_SURFACE)
        | CV2_SHIM_CONSTANTS
        | set(NUMPY_SHIM_SURFACE)
        | HELPER_NAMES
        | {"OpenCv", "Mat", "Dtype", "PointArray", "Points", "Point", "RotatedRect"}
    )
    extra = sorted(exports - allowed)
    assert not extra, f"shim exports outside the surface and helpers: {extra}"
