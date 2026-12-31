# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
from typing import TYPE_CHECKING

from src.tests.constants import (
    CURRENT_DIR,
    ERRORS_CSV_PATH,
    MULTIMARKED_CSV_PATH,
    RESULTS_CSV_PATH,
    SAMPLES_DIR,
)
from src.tests.test_samples.sample2.boilerplate import (
    CONFIG_BOILERPLATE,
    TEMPLATE_BOILERPLATE,
)
from src.tests.utils import (
    extract_all_csv_outputs,
    extract_output_data,
    generate_write_jsons_and_run,
)

if TYPE_CHECKING:
    from pathlib import Path

write_jsons_and_run = generate_write_jsons_and_run(
    sample_path=CURRENT_DIR.joinpath("test_samples", "sample2"),
    template_boilerplate=TEMPLATE_BOILERPLATE,
    config_boilerplate=CONFIG_BOILERPLATE,
)


WARP_ON_POINTS_DIR = SAMPLES_DIR / "experimental/1-timelines-and-dots/warp-on-points"


def set_marker_processing_shape(template, divisor) -> None:
    options = template["preProcessors"][0]["options"]
    options["processingImageShape"] = [1640 // divisor, 1332 // divisor]
    options["markerDimensions"] = [20, 20]


def test_config_low_dimensions_error_case(mocker, tmp_path: Path) -> None:
    output_dir = write_jsons_and_run(
        mocker,
        tmp_path,
        modify_template=lambda template: set_marker_processing_shape(template, 4),
    )

    error_rows = extract_output_data(output_dir / ERRORS_CSV_PATH)
    assert error_rows["file_id"].to_list() == ["sample.jpg"]
    assert error_rows["score"].to_list() == ["NA"]


def test_config_low_dimensions_safe_case(mocker, tmp_path: Path, snapshot) -> None:
    output_dir = write_jsons_and_run(
        mocker,
        tmp_path,
        modify_template=lambda template: set_marker_processing_shape(template, 2),
    )
    assert snapshot == extract_all_csv_outputs(output_dir)


def test_remap_griddata_warp_without_colored_outputs(mocker, tmp_path: Path) -> None:
    remap_template = json.loads(
        (WARP_ON_POINTS_DIR / "template-remap.json").read_text()
    )
    run_remap_warp = generate_write_jsons_and_run(
        WARP_ON_POINTS_DIR, template_boilerplate=remap_template
    )
    output_dir = run_remap_warp(mocker, tmp_path)

    results = extract_output_data(output_dir / RESULTS_CSV_PATH)
    assert sorted(results["file_id"]) == ["1-omr-warp.jpg", "2-omr-warp.jpg"]


def test_different_bubble_dimensions(mocker, tmp_path: Path) -> None:
    original_output_dir = write_jsons_and_run(mocker, tmp_path / "original")
    original_output_data = extract_output_data(original_output_dir / RESULTS_CSV_PATH)
    assert len(original_output_data) == 1

    def modify_template(template) -> None:
        # Incorrect global bubble size
        template["bubbleDimensions"] = [5, 5]
        # Correct bubble size for MCQBlock1a1
        template["fieldBlocks"]["MCQBlock1a1"]["bubbleDimensions"] = [32, 32]
        # Incorrect bubble size for MCQBlock1a11
        template["fieldBlocks"]["MCQBlock1a11"]["bubbleDimensions"] = [5, 5]

    output_dir = write_jsons_and_run(
        mocker, tmp_path / "modified", modify_template=modify_template
    )
    assert extract_output_data(output_dir / RESULTS_CSV_PATH).empty

    output_data = extract_output_data(output_dir / MULTIMARKED_CSV_PATH)
    equal_columns = [f"q{i}" for i in range(1, 18)]
    assert (
        output_data[equal_columns].iloc[0].to_list()
        == original_output_data[equal_columns].iloc[0].to_list()
    )
    unequal_columns = [f"q{i}" for i in range(168, 185)]
    assert (
        output_data[unequal_columns].iloc[0].to_list()
        != original_output_data[unequal_columns].iloc[0].to_list()
    )
