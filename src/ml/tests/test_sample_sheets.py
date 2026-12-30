# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import numpy as np

from src.ml.sample_sheets import (
    INACCURATE_SAMPLE_DIRS,
    collect_sample_directories,
    collect_sheet_images,
    draw_scan_box_mask,
    find_nearest_config,
    get_sheet_design_key,
    read_sheet_response,
    shift_scan_boxes_by_homography,
    split_sheets_by_design,
)
from src.utils.sheet_context import SheetContext


def test_sample_directories_skip_inaccurate_samples() -> None:
    sample_dirs = collect_sample_directories(Path("samples"))

    assert Path("samples/1-mobile-camera") in sample_dirs
    assert not set(INACCURATE_SAMPLE_DIRS) & set(sample_dirs)


def test_sheet_images_stop_at_nested_templates(tmp_path) -> None:
    (tmp_path / "batch").mkdir()
    (tmp_path / "nested").mkdir()
    for path in ("a.jpg", "batch/b.PNG", "nested/c.jpg", "notes.txt"):
        (tmp_path / path).touch()
    (tmp_path / "nested" / "template.json").touch()

    assert collect_sheet_images(tmp_path) == [
        tmp_path / "a.jpg",
        tmp_path / "batch/b.PNG",
    ]


def test_nearest_config_stays_inside_sample(tmp_path) -> None:
    sample_dir = tmp_path / "sample"
    (sample_dir / "batch").mkdir(parents=True)
    (tmp_path / "config.json").touch()

    assert find_nearest_config(sample_dir / "batch", sample_dir) is None
    (sample_dir / "config.json").touch()
    assert find_nearest_config(sample_dir / "batch", sample_dir) == (
        sample_dir / "config.json"
    )


def test_classical_reread_matches_ground_truth(mobile_camera_sheet) -> None:
    response = read_sheet_response(
        mobile_camera_sheet,
        mobile_camera_sheet.gray_image,
        mobile_camera_sheet.colored_image,
    )

    assert response == mobile_camera_sheet.response
    assert response


def test_split_keeps_each_design_on_one_side(small_sheet, mobile_camera_sheet) -> None:
    training, holdout = split_sheets_by_design(
        [small_sheet, mobile_camera_sheet, mobile_camera_sheet], 0.3, seed=0
    )

    training_designs = {get_sheet_design_key(sheet) for sheet in training}
    holdout_designs = {get_sheet_design_key(sheet) for sheet in holdout}
    assert training
    assert holdout
    assert not training_designs & holdout_designs


def test_scan_box_mask_marks_layout(mobile_camera_sheet) -> None:
    mask = draw_scan_box_mask(mobile_camera_sheet.file_template, (64, 48))

    assert mask.shape == (64, 48)
    assert 0 < (mask > 0).mean() < 1


def test_scan_box_nudge_follows_translation(mobile_camera_sheet) -> None:
    template = mobile_camera_sheet.file_template
    template = template.get_copy_for_file(
        template.template_layout.get_copy_for_shifting(),
        SheetContext.create_for_file(
            mobile_camera_sheet.image_path, template.tuning_config
        ),
    )
    height, width = mobile_camera_sheet.gray_image.shape[:2]
    translation = np.array([[1, 0, 4], [0, 1, -2], [0, 0, 1]], dtype=np.float64)

    shift_scan_boxes_by_homography(template, translation, (height, width))

    template_width, template_height = template.template_dimensions
    scan_box = template.all_fields[0].scan_boxes[0]
    assert scan_box.shifts == [
        round(4 * template_width / width),
        round(-2 * template_height / height),
    ]
    original_box = mobile_camera_sheet.file_template.all_fields[0].scan_boxes[0]
    assert original_box.shifts == [0, 0]


def test_nudge_with_identity_keeps_response(mobile_camera_sheet) -> None:
    response = read_sheet_response(
        mobile_camera_sheet,
        mobile_camera_sheet.gray_image,
        mobile_camera_sheet.colored_image,
        np.eye(3),
    )

    assert response == mobile_camera_sheet.response
