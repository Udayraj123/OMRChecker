# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import re
import shutil
from pathlib import Path

import pytest

from src.tests.constants import CURRENT_DIR
from src.tests.test_samples.sample1.boilerplate import TEMPLATE_BOILERPLATE
from src.tests.utils import (
    generate_write_jsons_and_run,
    run_entry_point,
    setup_mocker_patches,
)
from src.utils.exceptions import InputConfigurationError
from src.utils.validations import SchemaValidationError

SAMPLE_PATH = CURRENT_DIR.joinpath("test_samples", "sample1")

write_jsons_and_run = generate_write_jsons_and_run(
    sample_path=SAMPLE_PATH, template_boilerplate=TEMPLATE_BOILERPLATE
)


def set_field_block_value(key, value):
    def modify_template(template) -> None:
        template["fieldBlocks"]["MCQ_Block_1"][key] = value

    return modify_template


def set_template_value(key, value):
    def modify_template(template) -> None:
        template[key] = value

    return modify_template


def add_overlapping_field_block(template) -> None:
    template["fieldBlocks"]["New_Block"] = {
        **template["fieldBlocks"]["MCQ_Block_1"],
        "fieldLabels": ["q5"],
    }


def test_no_input_dir(mocker, tmp_path: Path) -> None:
    setup_mocker_patches(mocker)
    with pytest.raises(
        FileNotFoundError, match="Given input directory does not exist: 'X'"
    ):
        run_entry_point("X", tmp_path)


def test_no_template(mocker, tmp_path: Path) -> None:
    setup_mocker_patches(mocker)
    input_dir = tmp_path / "sample1"
    input_dir.mkdir()
    shutil.copy(SAMPLE_PATH / "sample.png", input_dir)
    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"No template file found in the directory tree of {input_dir}"),
    ):
        run_entry_point(input_dir, tmp_path / "outputs")


@pytest.mark.parametrize(
    "modify_template",
    [
        pytest.param(lambda _: {}, id="empty"),
        pytest.param(set_field_block_value("bubbleFieldType", "X"), id="bubble_type"),
        pytest.param(
            set_template_value("outputColumns", {"sortType": "ABC"}), id="sort_type"
        ),
        pytest.param(
            set_template_value("outputColumns", {"sortOrder": "ABC"}), id="sort_order"
        ),
    ],
)
def test_schema_invalid_template(mocker, tmp_path: Path, modify_template) -> None:
    template_path = Path("sample1", "template.json")
    with pytest.raises(
        SchemaValidationError,
        match=re.escape(f"Provided Template JSON is Invalid: '{template_path}'"),
    ):
        write_jsons_and_run(mocker, tmp_path, modify_template=modify_template)


@pytest.mark.parametrize(
    ("modify_template", "message"),
    [
        pytest.param(
            set_field_block_value("fieldLabels", ["q1..100"]),
            "Overflowing field block 'MCQ_Block_1' with origin [65.0, 60.0] and dimensions [189.0, 5173.0] in template with dimensions [300, 400]",
            id="overflow",
        ),
        pytest.param(
            add_overlapping_field_block,
            "The field strings for field block New_Block overlap with other existing fields: {'q5'}",
            id="field_overlap",
        ),
        pytest.param(
            set_template_value("customLabels", {"label1": ["q1..2", "q2..3"]}),
            "Given field string 'q2..3' has overlapping field(s) with other fields in 'Custom Label: label1': ['q1..2', 'q2..3']",
            id="custom_label_overlap_single",
        ),
        pytest.param(
            set_template_value(
                "customLabels", {"label1": ["q1..2"], "label2": ["q2..3"]}
            ),
            "The field strings for custom label 'label2' overlap with other existing custom labels",
            id="custom_label_overlap_multiple",
        ),
        pytest.param(
            set_template_value("customLabels", {"Combined": ["qX", "qY"]}),
            "Missing field block label(s) in the given template for ['qX', 'qY'] from 'Combined'",
            id="missing_field_block_labels",
        ),
        pytest.param(
            set_template_value(
                "outputColumns", {"sortType": "CUSTOM", "customOrder": ["qX", "q1..5"]}
            ),
            "Some columns are missing in the field blocks for the given output columns",
            id="missing_output_columns",
        ),
    ],
)
def test_inconsistent_template(
    mocker, tmp_path: Path, modify_template, message
) -> None:
    with pytest.raises(InputConfigurationError) as error:
        write_jsons_and_run(mocker, tmp_path, modify_template=modify_template)
    assert str(error.value) == message


@pytest.mark.parametrize(
    "modify_template",
    [
        pytest.param(
            set_template_value("templateDimensions", [255, 400]), id="overflow_safe"
        ),
        pytest.param(
            set_template_value(
                "outputColumns", {"sortType": "CUSTOM", "customOrder": ["q1..4"]}
            ),
            id="partial_output_columns",
        ),
    ],
)
def test_valid_template_edge_case(mocker, tmp_path: Path, modify_template) -> None:
    write_jsons_and_run(mocker, tmp_path, modify_template=modify_template)
