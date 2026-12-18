# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
import pytest

from src.ml.distortion import generate_distorted_sheets
from src.ml.geometry_corrector import (
    CORRECTION_MODES,
    CorrectorTrainingSettings,
    augment_layout_pair,
    build_training_base,
    compute_flow_targets,
    compute_valid_flow_cells,
    evaluate_geometry_correction,
    fit_drift_homography,
    load_model_weights,
    predict_corner_offsets,
    prepare_model_input,
    save_model_weights,
    summarize_correction_rows,
    train_corner_drift_model,
)
from src.ml.sample_sheets import draw_scan_box_mask

pytest.importorskip("torch")

TINY_INPUT_SIZE = 64


@pytest.fixture(scope="module")
def tiny_trained_model(mobile_camera_sheet):
    settings = CorrectorTrainingSettings(
        steps=2, batch_size=2, input_size=TINY_INPUT_SIZE
    )
    mask = draw_scan_box_mask(
        mobile_camera_sheet.file_template, (TINY_INPUT_SIZE, TINY_INPUT_SIZE)
    )
    base = build_training_base(mobile_camera_sheet.gray_image, mask, TINY_INPUT_SIZE)
    return train_corner_drift_model([base], settings)


def test_model_input_has_page_and_mask_channels() -> None:
    page = np.random.default_rng(0).integers(0, 255, (90, 70), dtype=np.uint8)
    mask = np.zeros((90, 70), dtype=np.uint8)
    mask[10:20, 10:20] = 255

    model_input = prepare_model_input(page, mask, TINY_INPUT_SIZE)

    assert model_input.shape == (2, TINY_INPUT_SIZE, TINY_INPUT_SIZE)
    assert model_input.dtype == np.float32
    assert abs(float(model_input[0].mean())) < 1e-3
    assert float(model_input[1].max()) == pytest.approx(1.0)


def test_flow_targets_fit_back_to_an_affine_drift() -> None:
    rotation = cv2.getRotationMatrix2D((32, 32), 1.5, 1.01)
    rotation[:, 2] += (1.0, -2.0)
    drift = np.vstack([rotation, [0.0, 0.0, 1.0]])
    valid_cells = np.ones((8, 8), dtype=bool)

    fitted = fit_drift_homography(compute_flow_targets(drift, 64), valid_cells, 64)

    np.testing.assert_allclose(fitted, drift, atol=1e-3)


def test_valid_cells_follow_the_layout_mask() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[0:8, 0:8] = 255

    valid_cells = compute_valid_flow_cells(mask, 64)

    assert valid_cells[0, 0]
    assert not valid_cells[7, 7]


def test_layout_augmentation_keeps_shapes(mobile_camera_sheet) -> None:
    mask = draw_scan_box_mask(
        mobile_camera_sheet.file_template, (TINY_INPUT_SIZE, TINY_INPUT_SIZE)
    )
    base = build_training_base(mobile_camera_sheet.gray_image, mask, TINY_INPUT_SIZE)

    page, augmented_mask = augment_layout_pair(base, np.random.default_rng(0))

    assert page.shape == (TINY_INPUT_SIZE, TINY_INPUT_SIZE)
    assert augmented_mask.shape == (TINY_INPUT_SIZE, TINY_INPUT_SIZE)


def test_training_records_each_step(tiny_trained_model) -> None:
    _model, history = tiny_trained_model

    assert len(history.losses) == 2
    assert all(np.isfinite(history.losses))


def test_weights_round_trip_and_refinement(
    tiny_trained_model, mobile_camera_sheet, tmp_path
) -> None:
    model, _history = tiny_trained_model
    mask = draw_scan_box_mask(
        mobile_camera_sheet.file_template, (TINY_INPUT_SIZE, TINY_INPUT_SIZE)
    )
    weights_path = tmp_path / "model.pt"
    save_model_weights(model, weights_path, {"input_size": TINY_INPUT_SIZE})

    loaded_model, metadata = load_model_weights(weights_path)
    offsets = predict_corner_offsets(
        model, mobile_camera_sheet.gray_image, mask, 2, TINY_INPUT_SIZE
    )
    loaded_offsets = predict_corner_offsets(
        loaded_model, mobile_camera_sheet.gray_image, mask, 2, TINY_INPUT_SIZE
    )

    assert metadata == {"input_size": TINY_INPUT_SIZE}
    assert offsets.shape == (4, 2)
    np.testing.assert_allclose(offsets, loaded_offsets, atol=1e-4)


def test_evaluation_reports_every_correction_mode(
    tiny_trained_model, mobile_camera_sheet
) -> None:
    model, _history = tiny_trained_model
    distorted = generate_distorted_sheets(
        [mobile_camera_sheet], 1, seed=0, max_corner_shift_px=3
    )

    rows = evaluate_geometry_correction(model, distorted, 1, TINY_INPUT_SIZE)
    summary = summarize_correction_rows(rows)

    assert summary["image_count"] == 1
    assert summary["mean_error_before_px"] > 0
    assert rows[0]["sheet_match_without"] == distorted[0].classical_read_matches
    for mode in CORRECTION_MODES:
        assert 0 <= summary[f"field_match_{mode}"] <= 1
