# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The portable ImageUtils functions match the original formulas exactly."""

from __future__ import annotations

import random

import cv2
import numpy as np
import pytest
from shapely import LineString, Point

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.processors.constants import EDGE_TYPES_IN_ORDER, EdgeType
from src.utils import image_ops
from src.utils.image import ImageUtils
from src.utils.math import MathUtils

RANDOM_SEED = 20261207


def _reference_gamma(image, gamma: float) -> np.ndarray:
    # ImageUtils.adjust_gamma as it stood before the port.
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]
    ).astype("uint8")
    return cv2.LUT(image, table)


def _reference_pad_from_center(
    image, padding_width, padding_height=0, value=255
) -> tuple[np.ndarray, list[int]]:
    input_height, input_width = image.shape[:2]
    pad_range = [
        padding_height,
        padding_height + input_height,
        padding_width,
        padding_width + input_width,
    ]
    white_image = value * np.ones(
        (padding_height * 2 + input_height, padding_width * 2 + input_width),
        np.uint8,
    )
    white_image[pad_range[0] : pad_range[1], pad_range[2] : pad_range[3]] = image
    return white_image, pad_range


def _reference_clip(rectangle, image) -> list[list[int]]:
    h, w = image.shape[:2]
    zone_start, zone_end = rectangle
    zone_start = [max(0, zone_start[0]), max(0, zone_start[1])]
    zone_end = [max(0, zone_end[0]), max(0, zone_end[1])]
    zone_start = [min(w, zone_start[0]), min(h, zone_start[1])]
    zone_end = [min(w, zone_end[0]), min(h, zone_end[1])]
    return [zone_start, zone_end]


def _reference_resize_single(image, u_width=None, u_height=None) -> np.ndarray:
    h, w = image.shape[:2]
    if u_height is None:
        u_height = int(h * u_width / w)
    if u_width is None:
        u_width = int(w * u_height / h)
    if u_height == h and u_width == w:
        return image
    return cv2.resize(image, (int(u_width), int(u_height)))


def _random_image(rng: random.Random, height: int, width: int) -> np.ndarray:
    return np.array(
        [[rng.randint(0, 255) for _ in range(width)] for _ in range(height)],
        dtype=np.uint8,
    )


def test_gamma_table_is_the_truncated_power_curve() -> None:
    for gamma in (0.5, 1.0, 2.2, 3.0):
        expected = np.array(
            [((i / 255.0) ** (1.0 / gamma)) * 255 for i in np.arange(0, 256)]
        ).astype("uint8")
        assert image_ops.gamma_lookup_table(gamma) == expected.tolist()


def test_adjust_gamma_matches_the_original_lut() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    for gamma in (0.4, 1.0, 2.2):
        image = _random_image(rng, 9, 13)
        assert np.array_equal(
            image_ops.adjust_gamma(image, gamma),
            _reference_gamma(image, gamma),
        )
        assert np.array_equal(
            ImageUtils.adjust_gamma(image, gamma),
            _reference_gamma(image, gamma),
        )


def test_pad_from_center_matches_the_original_paste() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    for padding_width, padding_height in ((0, 0), (3, 0), (2, 5)):
        image = _random_image(rng, 6, 8)
        expected, expected_range = _reference_pad_from_center(
            image, padding_width, padding_height, 255
        )
        padded = image_ops.pad_image_from_center(image, padding_width, padding_height)
        assert np.array_equal(padded, expected)
        found_range = image_ops.pad_range_from_center(
            6, 8, padding_width, padding_height
        )
        assert [
            found_range.top,
            found_range.bottom,
            found_range.left,
            found_range.right,
        ] == (expected_range)
        wrapped, wrapped_range = ImageUtils.pad_image_from_center(
            image, padding_width, padding_height
        )
        assert np.array_equal(wrapped, expected)
        assert wrapped_range == expected_range


@pytest.mark.parametrize(
    ("start", "end"),
    [([-5, 3], [40, 50]), ([2, 2], [6, 9]), ([0, 0], [100, 100]), ([60, 70], [80, 90])],
)
def test_clip_zone_matches_the_original(start: list[int], end: list[int]) -> None:
    image = np.zeros((30, 50), dtype=np.uint8)
    expected = _reference_clip([start, end], image)
    zone_start = LayoutPoint(start[0], start[1])
    zone_end = LayoutPoint(end[0], end[1])
    assert image_ops.clip_zone_to_bounds(zone_start, zone_end, 50, 30) == expected
    assert ImageUtils.clip_zone_to_image_bounds([start, end], image) == expected


@pytest.mark.parametrize(
    "rotation",
    [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE],
)
def test_rotate_matches_cv2_and_keeps_shape_when_asked(rotation: int) -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    image = _random_image(rng, 5, 9)
    assert np.array_equal(
        image_ops.rotate_image(image, rotation), cv2.rotate(image, rotation)
    )
    kept = image_ops.rotate_keep_shape(image, rotation)
    assert kept.shape == image.shape
    assert np.array_equal(
        ImageUtils.rotate(image, rotation, keep_original_shape=True),
        _reference_resize_single(cv2.rotate(image, rotation), 9, 5),
    )


def test_resize_resolves_a_missing_side_from_the_aspect_ratio() -> None:
    image = np.zeros((40, 80), dtype=np.uint8)
    size = image_ops.resize_target_size(40, 80, 40, None)
    assert (size.width, size.height) == (40, 20)
    same = image_ops.resize_target_size(40, 80, None, 40)
    assert (same.width, same.height) == (80, 40)
    assert image_ops.resize_image(image, 40, 20).shape == (20, 40)
    assert image_ops.resize_image(image, 80, 40) is image
    assert ImageUtils.resize_single(image, 40, None).shape == (20, 40)


def test_normalize_matches_cv2_and_skips_flat_images() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    image = _random_image(rng, 7, 7)
    expected = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    assert np.array_equal(
        image_ops.normalize_image(image, 0, 255, cv2.NORM_MINMAX), expected
    )
    flat = np.full((4, 4), 90, dtype=np.uint8)
    assert image_ops.normalize_image(flat, 0, 255, cv2.NORM_MINMAX) is flat


def test_normalize_handles_colour_and_flat_colour_images_like_numpy() -> None:
    # The original tested image.max() == image.min() over every channel; cv2.minMaxLoc rejects colour.
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    colour = rng.randint(0, 255)
    colour_image = np.array(
        [[[rng.randint(0, 255) for _ in range(3)] for _ in range(4)] for _ in range(3)],
        dtype=np.uint8,
    )
    flat_colour = np.full((3, 4, 3), colour, dtype=np.uint8)
    assert (
        image_ops.normalize_image(flat_colour, 0, 255, cv2.NORM_MINMAX) is flat_colour
    )
    normalized = image_ops.normalize_image(colour_image, 0, 255, cv2.NORM_MINMAX)
    assert normalized.shape == colour_image.shape
    assert int(normalized.min()) == 0
    assert int(normalized.max()) == 255


def test_overlay_matches_the_original_copy_and_add() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    first = _random_image(rng, 6, 6)
    second = _random_image(rng, 6, 6)
    expected = first.copy()
    cv2.addWeighted(expected, 0.3, second, 0.7, 0, expected)
    assert np.array_equal(image_ops.overlay_image(first, second, 0.3), expected)
    assert np.array_equal(ImageUtils.overlay_image(first, second, 0.3), expected)


def test_extract_contours_reads_the_contours_of_the_opencv_pair() -> None:
    contour = np.array([[[0, 0]], [[1, 1]]], dtype=np.int32)
    hierarchy = np.zeros((1, 1, 4), dtype=np.int32)
    assert image_ops.extract_contours_from_find_result(([contour], hierarchy)) == [
        contour
    ]


def test_point_segment_distance_matches_shapely() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    for _ in range(2000):
        a = (rng.randint(-50, 300), rng.randint(-50, 300))
        b = (rng.randint(-50, 300), rng.randint(-50, 300))
        p = (rng.randint(-50, 300), rng.randint(-50, 300))
        if a == b:
            continue
        expected = Point(p).distance(LineString([a, b]))
        found = image_ops.point_segment_distance(
            LayoutPoint(float(p[0]), float(p[1])),
            LayoutPoint(float(a[0]), float(a[1])),
            LayoutPoint(float(b[0]), float(b[1])),
        )
        assert abs(found - expected) <= 1e-12 * max(1.0, expected)


def _reference_split(patch_corners, source_contour) -> tuple[np.ndarray, dict]:
    # ImageUtils.split_patch_contour_on_corners before the port (shapely and logging removed).
    ordered_patch_corners, _ = MathUtils.order_four_points(
        patch_corners, dtype="float32"
    )
    source_contour = np.asarray(source_contour, dtype=np.float32)
    edge_contours_map = {edge_type: [] for edge_type in EDGE_TYPES_IN_ORDER}
    edge_line_strings = {
        edge_type: LineString(
            [ordered_patch_corners[i], ordered_patch_corners[(i + 1) % 4]]
        )
        for i, edge_type in enumerate(EDGE_TYPES_IN_ORDER)
    }
    for boundary_point in source_contour:
        edge_distances = [
            (Point(boundary_point).distance(edge_line_strings[edge_type]), edge_type)
            for edge_type in EDGE_TYPES_IN_ORDER
        ]
        _min_distance, nearest_edge_type = min(edge_distances)
        edge_contours_map[nearest_edge_type].append(tuple(boundary_point))
    for i, edge_type in enumerate(EDGE_TYPES_IN_ORDER):
        start_point = ordered_patch_corners[i]
        end_point = ordered_patch_corners[(i + 1) % 4]
        edge_contour = edge_contours_map[edge_type]
        if len(edge_contour) == 0:
            pass
        elif MathUtils.distance(start_point, edge_contour[-1]) < MathUtils.distance(
            start_point, edge_contour[0]
        ):
            edge_contour.reverse()
        edge_contour.insert(0, tuple(start_point))
        edge_contour.append(tuple(end_point))
    return ordered_patch_corners, edge_contours_map


def _edge(found: image_ops.ContourSplit, edge_type: str) -> list[LayoutPoint]:
    return {
        EdgeType.TOP: found.top,
        EdgeType.RIGHT: found.right,
        EdgeType.BOTTOM: found.bottom,
        EdgeType.LEFT: found.left,
    }[edge_type]


def _random_quad_and_contour(rng: random.Random) -> tuple[list, np.ndarray]:
    x0, y0 = rng.randint(0, 200), rng.randint(0, 200)
    x1, y1 = x0 + rng.randint(20, 150), y0 + rng.randint(20, 150)
    corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    rng.shuffle(corners)
    contour = np.array(
        [[rng.randint(x0 - 5, x1 + 5), rng.randint(y0 - 5, y1 + 5)] for _ in range(60)],
        dtype=np.int32,
    )
    return corners, contour


def test_split_matches_the_original_on_random_contours() -> None:
    rng = random.Random(RANDOM_SEED)  # noqa: S311 - reproducible test data
    for _ in range(60):
        corners, contour = _random_quad_and_contour(rng)
        expected_corners, expected_map = _reference_split(corners, contour)
        found = image_ops.split_contour_on_corners(
            [LayoutPoint(float(x), float(y)) for x, y in corners],
            [
                LayoutPoint(float(x), float(y))
                for x, y in np.asarray(contour, dtype=np.float32).tolist()
            ],
        )
        assert [(p.x, p.y) for p in found.corners] == [
            (float(x), float(y)) for x, y in np.asarray(expected_corners).tolist()
        ]
        for edge_type in EDGE_TYPES_IN_ORDER:
            assert [(p.x, p.y) for p in _edge(found, edge_type)] == [
                (float(x), float(y)) for x, y in expected_map[edge_type]
            ]


def test_split_breaks_equal_distances_alphabetically_like_python_min() -> None:
    # A point equidistant from the TOP and BOTTOM edges goes to BOTTOM, as min over (distance, name) does.
    corners = [[0, 0], [10, 0], [10, 10], [0, 10]]
    contour = np.array([[5, 5]], dtype=np.int32)
    _, expected_map = _reference_split(corners, contour)
    found = image_ops.split_contour_on_corners(
        [LayoutPoint(float(x), float(y)) for x, y in corners],
        [LayoutPoint(5.0, 5.0)],
    )
    assert [(p.x, p.y) for p in _edge(found, EdgeType.BOTTOM)] == [
        (float(x), float(y)) for x, y in expected_map[EdgeType.BOTTOM]
    ]


def test_extract_contours_refuses_a_findcontours_result_that_is_not_a_pair() -> None:
    # The guard the wrapper had at HEAD: a malformed findContours result is a RuntimeError, not an unpacking error.
    with pytest.raises(RuntimeError, match="must return"):
        ImageUtils.extract_contours((np.zeros((1, 1, 2)), None, None, None))


def test_extract_contours_returns_the_contours_of_a_findcontours_pair() -> None:
    contours = [np.zeros((1, 1, 2))]
    assert ImageUtils.extract_contours((contours, None)) is contours
