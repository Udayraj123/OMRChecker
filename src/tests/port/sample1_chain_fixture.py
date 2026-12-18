# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Records sample 1 end to end: CropPage, CropOnMarkers, bubble stage and the written CSV row.

Generated and git-ignored (ts/fixtures/sample1_chain.json). The TS gate
(ts/src/algorithm/template/template_sheet.test.ts) runs the chain from the recorded raw page and compares the
answers with the CSV Python wrote in the same run.
"""

from __future__ import annotations

import csv
import json
import runpy
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.algorithm.template.detection.bubbles_threshold.bubble_field_detection import (
    BubblesFieldDetection,
)
from src.algorithm.template.detection.bubbles_threshold.objects import (
    BubblesFieldInterpretation,
    BubblesThresholdInterpretationPass,
)
from src.algorithm.template.layout.template_layout import TemplateLayout
from src.processors.CropPage import CropPage
from src.processors.internal.WarpOnPointsCommon import WarpOnPointsCommon
from src.schemas.defaults.config import CONFIG_DEFAULTS
from src.tests.port.image_files import write_image

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "ts" / "fixtures" / "sample1_chain.json"
SAMPLE = REPO_ROOT / "samples" / "1-mobile-camera"


def _image(name: str, array: np.ndarray) -> dict[str, Any]:
    return {"file": write_image(f"sample1_{name}", array)}


def _points(points: Any) -> list[list[float]]:  # noqa: ANN401
    return [[float(p[0]), float(p[1])] for p in np.asarray(points).reshape(-1, 2)]


def _read_csv_row(out_dir: Path) -> dict[str, str]:
    """Answer columns only: the path columns are machine-specific and never compared."""
    results = sorted((out_dir / "MobileCamera" / "Results").glob("Results_*.csv"))
    with results[0].open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    return {k: v for k, v in row.items() if k not in {"input_path", "output_path"}}


def _restore_originals(originals: dict[str, Any]) -> None:
    CropPage.apply_filter = originals["cp_apply"]
    TemplateLayout.get_concatenated_omr_response = originals["concat"]
    CropPage.find_page_contour_and_corners = originals["sheet"]
    WarpOnPointsCommon.get_perspective_transform_matrix = originals["matrix"]
    BubblesFieldDetection.run_detection = originals["run"]
    BubblesFieldInterpretation.update_common_interpretations = originals["common"]
    BubblesThresholdInterpretationPass.get_fallback_threshold = originals["fallback"]
    BubblesThresholdInterpretationPass.get_outlier_deviation_threshold = originals[
        "outlier"
    ]


def build_case() -> dict[str, Any]:
    """Runs sample 1 once and returns the chain recorded at each boundary."""
    record: dict[str, Any] = {"matrices": {}, "fields": [], "custom_labels": {}}
    originals: dict[str, Any] = {
        "cp_apply": CropPage.apply_filter,
        "sheet": CropPage.find_page_contour_and_corners,
        "matrix": WarpOnPointsCommon.get_perspective_transform_matrix,
        "run": BubblesFieldDetection.run_detection,
        "common": BubblesFieldInterpretation.update_common_interpretations,
        "fallback": BubblesThresholdInterpretationPass.get_fallback_threshold,
        "outlier": BubblesThresholdInterpretationPass.get_outlier_deviation_threshold,
        "concat": TemplateLayout.get_concatenated_omr_response,
    }

    def cp_apply(self, image, colored_image, template, file_path):  # noqa: ANN202
        record["crop_page_input"] = _image("crop_page_input", image)
        out = originals["cp_apply"](self, image, colored_image, template, file_path)
        record["crop_page_output"] = _image("crop_page_output", out[0])
        return out

    def sheet(self, image, colored_image, file_path):  # noqa: ANN202
        found_sheet, contour = originals["sheet"](self, image, colored_image, file_path)
        record["crop_page_sheet"] = _points(found_sheet)
        return found_sheet, contour

    def matrix(self, parsed_control_points, *args, **kwargs):  # noqa: ANN202
        result = originals["matrix"](self, parsed_control_points, *args, **kwargs)
        transform, dims, destination = result
        record["matrices"][type(self).__name__] = {
            "control": _points(parsed_control_points),
            "destination": _points(destination),
            "dims": [int(dims[0]), int(dims[1])],
            "transform": [[float(v) for v in row] for row in np.asarray(transform)],
        }
        return result

    def run_detection(self, field, gray_image, _colored_image):  # noqa: ANN202
        originals["run"](self, field, gray_image, _colored_image)
        record["fields"].append(
            {
                "label": str(field.field_label),
                "bubbles": [
                    {
                        "value": str(mean.item_reference.bubble_value),
                        "x": int(mean.item_reference.get_shifted_position()[0]),
                        "y": int(mean.item_reference.get_shifted_position()[1]),
                        "w": int(mean.item_reference.bubble_dimensions[0]),
                        "h": int(mean.item_reference.bubble_dimensions[1]),
                        "mean": float(mean.mean_value),
                    }
                    for mean in self.field_bubble_means
                ],
            }
        )

    def update_common(self):  # noqa: ANN202
        originals["common"](self)
        field_record = next(
            entry
            for entry in record["fields"]
            if entry["label"] == self.field.field_label
        )
        field_record["attempted"] = [
            bi.is_attempted for bi in self.bubble_interpretations
        ]
        field_record["is_multi_marked"] = bool(self.is_multi_marked)
        field_record["local_threshold"] = float(self.local_threshold_for_field)

    def fallback(self, file_path, field_wise_means_and_refs):  # noqa: ANN202
        result = originals["fallback"](self, file_path, field_wise_means_and_refs)
        record["file_fallback_threshold"] = float(result)
        return result

    def outlier(self, file_path, all_outlier_deviations):  # noqa: ANN202
        result = originals["outlier"](self, file_path, all_outlier_deviations)
        record["file_outlier_threshold"] = float(result)
        return result

    def concat(self, raw_omr_response):  # noqa: ANN202
        # The parsed labels (ranges expanded) are what production concatenates.
        record["custom_labels"] = {
            column: list(labels) for column, labels in self.custom_labels.items()
        }
        return originals["concat"](self, raw_omr_response)

    TemplateLayout.get_concatenated_omr_response = concat
    CropPage.apply_filter = cp_apply
    CropPage.find_page_contour_and_corners = sheet
    WarpOnPointsCommon.get_perspective_transform_matrix = matrix
    BubblesFieldDetection.run_detection = run_detection
    BubblesFieldInterpretation.update_common_interpretations = update_common
    BubblesThresholdInterpretationPass.get_fallback_threshold = fallback
    BubblesThresholdInterpretationPass.get_outlier_deviation_threshold = outlier
    out_dir = Path(tempfile.mkdtemp(prefix="sample1-chain-"))
    sys.argv = ["main.py", "-i", str(SAMPLE), "-o", str(out_dir)]
    try:
        runpy.run_path(str(REPO_ROOT / "main.py"), run_name="__main__")
    except SystemExit:
        pass
    finally:
        _restore_originals(originals)

    record["thresholding"] = dict(CONFIG_DEFAULTS["thresholding"].items())
    record["csv_row"] = _read_csv_row(out_dir)
    return record


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_case()), encoding="utf-8")
