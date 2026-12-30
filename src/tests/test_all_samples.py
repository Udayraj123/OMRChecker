# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import ctypes.util
from dataclasses import dataclass
from importlib.util import find_spec

import pytest

from src import entry
from src.algorithm.template.template import Template
from src.schemas.defaults import CONFIG_DEFAULTS
from src.tests.constants import SAMPLES_DIR
from src.tests.utils import assert_image_snapshot, extract_output_data

requires_easyocr = pytest.mark.skipif(
    find_spec("easyocr") is None, reason="easyocr extra not installed"
)
requires_zbar = pytest.mark.skipif(
    ctypes.util.find_library("zbar") is None, reason="native zbar not installed"
)


@dataclass(frozen=True)
class SampleCase:
    path: str
    checked_dir: str | None = None
    image_names: tuple[str, ...] = ()
    estimate_sheet_counts: tuple[int, ...] | None = None
    result_file_ids: frozenset[str] | None = None
    assert_moderation_columns: bool = False


def sample(
    path,
    checked_dir=None,
    image_names=(),
    marks=(),
    *,
    estimate_sheet_counts=None,
    result_file_ids=None,
    assert_moderation_columns=False,
):
    case = SampleCase(
        path=path,
        checked_dir=checked_dir,
        image_names=tuple(image_names),
        estimate_sheet_counts=estimate_sheet_counts,
        result_file_ids=result_file_ids,
        assert_moderation_columns=assert_moderation_columns,
    )
    return pytest.param(case, id=path, marks=marks)


SAMPLES = [
    sample("1-mobile-camera"),
    sample("2-omr-marker", "ScanBatch1/CheckedOMRs", ["camscanner-1.jpg"]),
    sample("3-answer-key/bonus-marking"),
    sample(
        "3-answer-key/bonus-marking-grouping",
        "CheckedOMRs",
        ["IMG_20201116_143512.jpg"],
    ),
    sample("3-answer-key/using-csv"),
    # The exact result IDs prove the answer-key image is not processed as a sheet.
    sample(
        "3-answer-key/using-image",
        result_file_ids=frozenset({"angle-1.jpg", "angle-2.jpg", "angle-3.jpg"}),
    ),
    sample("3-answer-key/using-image-grouping", "CheckedOMRs", ["angle-1.jpg"]),
    sample("3-answer-key/conditional-sets"),
    # Empty captured estimates cover the default-disabled CLI behavior.
    sample("3-answer-key/weighted-answers", estimate_sheet_counts=()),
    sample("experimental/1-timelines-and-dots/four-dots"),
    sample("experimental/1-timelines-and-dots/two-dots-one-line"),
    sample("experimental/1-timelines-and-dots/two-lines"),
    sample("experimental/1-timelines-and-dots/warp-on-points"),
    sample("experimental/2-template-shifts", marks=requires_easyocr),
    sample("experimental/3-feature-based-alignment"),
    sample("experimental/4-doc-refine/crop-curved"),
    sample("experimental/5-ocr", marks=requires_easyocr),
    sample("experimental/6-qrcode", marks=requires_zbar),
    # Its config enables moderation; column assertions cover that output mode.
    sample(
        "experimental/8-sorting/alphabetical",
        assert_moderation_columns=True,
    ),
    # Its config enables estimates; the captured sheet count proves CLI reporting.
    sample("experimental/9-pdf", estimate_sheet_counts=(1,)),
    sample("community/Antibodyy"),
    sample("community/celin-mampilly"),
    sample("community/DomBrzezinski"),
    sample("community/EricSoOSU"),
    sample("community/ibrahimkilic"),
    sample("community/Sandeep-1507"),
    sample("community/Shamanth"),
    sample("community/UmarFarootAPS"),
    sample("community/JoyChopra1298"),
    sample("community/dxuian"),
    sample("community/samuelIkoli"),
    sample("community/UPSC-mock", marks=requires_easyocr),
]


@pytest.mark.parametrize("case", SAMPLES)
def test_run_sample(run_sample, mocker, snapshot, image_snapshot, case) -> None:
    shown_estimates = []
    if case.estimate_sheet_counts is not None:
        mocker.patch.object(entry, "print_run_estimate", shown_estimates.append)

    sample_outputs, output_dir = run_sample(mocker, case.path)
    assert snapshot == sample_outputs

    # Note: image snapshots are updated using the --image-snapshot-update flag
    for image_name in case.image_names:
        checked_images_dir = output_dir / case.checked_dir
        assert_image_snapshot(checked_images_dir, image_name, image_snapshot)
        assert_image_snapshot(
            checked_images_dir, f"colored/{image_name}", image_snapshot
        )

    if case.estimate_sheet_counts is not None:
        assert tuple(estimate.sheet_count for estimate in shown_estimates) == (
            case.estimate_sheet_counts
        )

    result_paths = sorted(output_dir.rglob("Results/Results_*.csv"))
    if case.result_file_ids is not None:
        actual_file_ids = {
            file_id
            for result_path in result_paths
            for file_id in extract_output_data(result_path)["file_id"]
        }
        assert actual_file_ids == case.result_file_ids

    if case.assert_moderation_columns:
        template = Template(SAMPLES_DIR / case.path / "template.json", CONFIG_DEFAULTS)
        expected_columns = sorted(template.all_parsed_labels)
        assert len(result_paths) == 1
        results = extract_output_data(result_paths[0])
        response_columns = [
            column
            for column in results.columns
            if column not in {"file_id", "input_path", "output_path", "score"}
        ]
        assert response_columns == expected_columns
        assert response_columns != template.output_columns
