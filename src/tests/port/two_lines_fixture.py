# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Records CropOnMarkers TWO_LINES on JoyChopra1298 from the Python run (the oracle).

Generated and git-ignored (ts/fixtures/two_lines.json). For each scan it records the image that reaches
the line preprocessor, the control points, the perspective matrix and the warped image, so the TS gate
can find the first stage that differs (AGENTS.md, First divergence).
"""

from __future__ import annotations

import json
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.processors.internal.CropOnDotLines import CropOnDotLines
from src.processors.internal.CropOnPatchesCommon import CropOnPatchesCommon
from src.processors.internal.WarpOnPointsCommon import WarpOnPointsCommon
from src.tests.port.image_files import write_image

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "ts" / "fixtures" / "two_lines.json"
SAMPLE = REPO_ROOT / "samples" / "community" / "JoyChopra1298"


def _points(points: Any) -> list[list[float]]:  # noqa: ANN401
    return [[float(p[0]), float(p[1])] for p in points]


def _template_options() -> dict[str, Any]:
    template = json.loads((SAMPLE / "template.json").read_text(encoding="utf-8"))
    step = next(
        pre for pre in template["preProcessors"] if pre["name"] == "CropOnMarkers"
    )
    return step["options"]


def build_case() -> dict[str, Any]:
    """Runs JoyChopra1298 once and returns the TWO_LINES stages for each scan."""
    scans: dict[str, dict[str, Any]] = {}
    gamma: dict[str, float] = {}
    current: dict[str, Any] = {}
    originals = {
        "extract": CropOnPatchesCommon.extract_control_destination_points,
        "warp": WarpOnPointsCommon.warp_perspective,
    }

    def extract(self, image, colored_image, file_path):  # noqa: ANN202
        if not isinstance(self, CropOnDotLines):
            return originals["extract"](self, image, colored_image, file_path)
        gamma["low"] = float(self.tuning_config.thresholding.GAMMA_LOW)
        name = Path(file_path).stem
        safe = "".join(c if c.isalnum() else "_" for c in name)
        current.clear()
        current["name"] = name
        scans[name] = {"input": write_image(f"two_lines_{safe}_input", image)}
        control, destination, edge_map = originals["extract"](
            self, image, colored_image, file_path
        )
        scans[name]["control_points"] = _points(control)
        scans[name]["destination_points"] = _points(destination)
        return control, destination, edge_map

    def warp(self, image, colored_image, transform_matrix, warped_dimensions):  # noqa: ANN202
        result = originals["warp"](
            self, image, colored_image, transform_matrix, warped_dimensions
        )
        if isinstance(self, CropOnDotLines) and current:
            name = current["name"]
            warped = result[0]
            scans[name]["matrix"] = [
                [float(v) for v in row] for row in np.asarray(transform_matrix)
            ]
            scans[name]["dims"] = [int(warped_dimensions[0]), int(warped_dimensions[1])]
            safe = "".join(c if c.isalnum() else "_" for c in name)
            scans[name]["warped"] = write_image(f"two_lines_{safe}_warped", warped)
        return result

    # Test-only monkeypatch of the recorded boundaries; the originals are restored in finally.
    # The recorder's hook returns the same tuple but is untyped; pyright cannot match the declared method.
    CropOnPatchesCommon.extract_control_destination_points = extract  # pyright: ignore[reportAttributeAccessIssue]
    WarpOnPointsCommon.warp_perspective = warp
    out_dir = Path(tempfile.mkdtemp(prefix="two-lines-"))
    sys.argv = ["main.py", "-i", str(SAMPLE), "-o", str(out_dir)]
    try:
        runpy.run_path(str(REPO_ROOT / "main.py"), run_name="__main__")
    except SystemExit:
        pass
    finally:
        CropOnPatchesCommon.extract_control_destination_points = originals["extract"]
        WarpOnPointsCommon.warp_perspective = originals["warp"]

    return {"options": _template_options(), "gamma_low": gamma["low"], "scans": scans}


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_case()), encoding="utf-8")
