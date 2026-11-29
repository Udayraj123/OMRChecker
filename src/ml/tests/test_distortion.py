# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json

import cv2
import numpy as np
import pytest

from src.ml.distortion import (
    MINIMUM_SHIFT_RATIO,
    build_image_corners,
    compute_corner_error_px,
    compute_distortion_homography,
    compute_field_match_rate,
    compute_tolerance_sweep,
    generate_corner_offsets,
    generate_distorted_sheets,
    generate_evaluation_sheets,
    resolve_max_corner_shift_px,
    save_distorted_sheets,
    warp_with_corner_offsets,
)


def test_homography_and_inverse_round_trip_corners() -> None:
    corner_offsets = generate_corner_offsets(np.random.default_rng(3), 400, 300, 12.0)
    corners = build_image_corners(400, 300)
    homography = compute_distortion_homography(400, 300, corner_offsets)

    drifted = cv2.perspectiveTransform(corners[None], homography)[0]
    recovered = cv2.perspectiveTransform(drifted[None], np.linalg.inv(homography))[0]

    np.testing.assert_allclose(drifted, corners + corner_offsets, atol=1e-3)
    np.testing.assert_allclose(recovered, corners, atol=1e-3)


def test_inverse_warp_restores_image_interior() -> None:
    image = np.zeros((200, 240), dtype=np.uint8)
    cv2.rectangle(image, (60, 50), (180, 150), 255, thickness=-1)
    corner_offsets = generate_corner_offsets(np.random.default_rng(1), 240, 200, 6.0)

    restored = warp_with_corner_offsets(
        warp_with_corner_offsets(image, corner_offsets), corner_offsets, inverse=True
    )

    interior = (slice(20, 180), slice(20, 220))
    difference = np.abs(restored[interior].astype(int) - image[interior].astype(int))
    assert difference.mean() < 2.0


def test_corner_offsets_are_seeded_and_bounded() -> None:
    first = generate_corner_offsets(np.random.default_rng(7), 500, 700, 10.0)
    second = generate_corner_offsets(np.random.default_rng(7), 500, 700, 10.0)
    other = generate_corner_offsets(np.random.default_rng(8), 500, 700, 10.0)

    largest_shift = np.linalg.norm(first, axis=1).max()
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)
    assert 10.0 * MINIMUM_SHIFT_RATIO - 1e-4 <= largest_shift <= 10.0 + 1e-4


def test_max_corner_shift_prefers_explicit_pixels() -> None:
    assert resolve_max_corner_shift_px((600, 400), None, 0.02) == pytest.approx(8.0)
    assert resolve_max_corner_shift_px((600, 400), 3.0, 0.02) == 3.0


def test_match_and_error_metrics() -> None:
    assert compute_field_match_rate({"q1": "A", "q2": "B"}, {"q1": "A"}) == 0.5
    assert compute_field_match_rate({}, {"q1": "A"}) == 1.0
    offsets = np.array([[3, 4], [0, 0], [0, 0], [0, 0]], dtype=np.float32)
    assert compute_corner_error_px(offsets, np.zeros_like(offsets)) == pytest.approx(
        1.25
    )


def test_distorted_sheets_are_deterministic_per_seed(small_sheet) -> None:
    first = generate_distorted_sheets([small_sheet], 2, seed=5, max_corner_shift_px=4)
    second = generate_distorted_sheets([small_sheet], 2, seed=5, max_corner_shift_px=4)

    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.corner_offsets, right.corner_offsets)
        np.testing.assert_array_equal(left.gray_image, right.gray_image)
        assert left.response == right.response
    assert not np.array_equal(first[0].corner_offsets, first[1].corner_offsets)


def test_zero_shift_is_always_tolerated(small_sheet) -> None:
    (row,) = compute_tolerance_sweep([small_sheet], [0.0], copies_per_sheet=1, seed=0)

    assert row["sheet_match_rate"] == 1.0
    assert row["field_match_rate"] == 1.0


def test_saved_labels_carry_geometry_and_ground_truth(small_sheet, tmp_path) -> None:
    distorted = generate_distorted_sheets(
        [small_sheet], 1, seed=0, max_corner_shift_px=5
    )

    (label,) = save_distorted_sheets(distorted, tmp_path)

    (label_path,) = (tmp_path / "labels").glob("*.json")
    assert json.loads(label_path.read_text()) == label
    saved_image = cv2.imread(label["image"], cv2.IMREAD_GRAYSCALE)
    assert saved_image is not None
    assert saved_image.shape == tuple(label["image_shape"])
    assert label["source_image"] == str(small_sheet.image_path)
    assert label["template"] == str(small_sheet.template_path)
    assert np.array(label["corner_offsets_px"]).shape == (4, 2)
    assert np.array(label["homography"]).shape == (3, 3)
    assert label["response"] == small_sheet.response
    assert label["classical_read_matches"] == (
        label["distorted_response"] == small_sheet.response
    )


def test_evaluation_sheets_have_exact_count(small_sheet, mobile_camera_sheet) -> None:
    distorted = generate_evaluation_sheets(
        [small_sheet, mobile_camera_sheet], 3, seed=0, max_shift_fraction=0.005
    )

    assert [item.sheet for item in distorted] == [
        small_sheet,
        mobile_camera_sheet,
        small_sheet,
    ]
