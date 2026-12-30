# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Small seeded perspective distortions of aligned pages, with classical-read labels."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.ml.sample_sheets import read_sheet_response

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from cv2.typing import MatLike

    from src.ml.sample_sheets import AlignedSheet

DEFAULT_MAX_SHIFT_FRACTION = 0.01
MINIMUM_SHIFT_RATIO = 0.5
UNSAFE_NAME_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class DistortedSheet:
    sheet: AlignedSheet
    corner_offsets: np.ndarray
    homography: np.ndarray
    gray_image: MatLike
    colored_image: MatLike | None
    response: dict[str, str]

    @property
    def classical_read_matches(self) -> bool:
        return self.response == self.sheet.response


def build_image_corners(width: int, height: int) -> np.ndarray:
    """Corners in (x, y) order: top-left, top-right, bottom-right, bottom-left."""
    return np.array(
        [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
    )


def resolve_max_corner_shift_px(
    image_shape: Sequence[int],
    max_corner_shift_px: float | None,
    max_shift_fraction: float = DEFAULT_MAX_SHIFT_FRACTION,
) -> float:
    if max_corner_shift_px is not None:
        return float(max_corner_shift_px)
    return max_shift_fraction * min(image_shape[:2])


def generate_corner_offsets(
    rng: np.random.Generator, width: int, height: int, max_corner_shift_px: float
) -> np.ndarray:
    """Shift + rotation + skew + scale + per-corner perspective, rescaled to the max shift."""
    corners = build_image_corners(width, height)
    relative_corners = corners - corners.mean(axis=0)
    relative_corners /= np.abs(relative_corners).max()
    rotation = np.stack([-relative_corners[:, 1], relative_corners[:, 0]], axis=1)
    skew = np.stack([relative_corners[:, 1], np.zeros(4)], axis=1)
    motion_weights = rng.uniform(-1.0, 1.0, size=4)
    raw_offsets = (
        motion_weights[0] * rotation
        + motion_weights[1] * skew
        + motion_weights[2] * relative_corners
        + rng.uniform(-1.0, 1.0, size=(1, 2))
        + rng.uniform(-1.0, 1.0, size=(4, 2))
    )
    largest_shift = float(np.linalg.norm(raw_offsets, axis=1).max())
    target_shift = max_corner_shift_px * rng.uniform(MINIMUM_SHIFT_RATIO, 1.0)
    return (raw_offsets * (target_shift / largest_shift)).astype(np.float32)


def compute_distortion_homography(
    width: int, height: int, corner_offsets: np.ndarray
) -> np.ndarray:
    corners = build_image_corners(width, height)
    return cv2.getPerspectiveTransform(
        corners, (corners + corner_offsets).astype(np.float32)
    )


def warp_with_corner_offsets(
    image: MatLike, corner_offsets: np.ndarray, *, inverse: bool = False
) -> MatLike:
    """Moves image corners by corner_offsets; inverse=True undoes that distortion."""
    height, width = image.shape[:2]
    homography = compute_distortion_homography(width, height, corner_offsets)
    flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if inverse else 0)
    return cv2.warpPerspective(
        image, homography, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )


def compute_corner_error_px(
    true_offsets: np.ndarray, predicted_offsets: np.ndarray
) -> float:
    """Mean Euclidean distance between true and predicted corner positions."""
    return float(np.linalg.norm(true_offsets - predicted_offsets, axis=1).mean())


def compute_field_match_rate(
    expected_response: dict[str, str], actual_response: dict[str, str]
) -> float:
    if not expected_response:
        return 1.0
    matching_count = sum(
        actual_response.get(field) == value
        for field, value in expected_response.items()
    )
    return matching_count / len(expected_response)


def create_distorted_sheet(
    sheet: AlignedSheet, rng: np.random.Generator, max_corner_shift_px: float
) -> DistortedSheet:
    height, width = sheet.gray_image.shape[:2]
    corner_offsets = generate_corner_offsets(rng, width, height, max_corner_shift_px)
    gray_image = warp_with_corner_offsets(sheet.gray_image, corner_offsets)
    colored_image = (
        None
        if sheet.colored_image is None
        else warp_with_corner_offsets(sheet.colored_image, corner_offsets)
    )
    return DistortedSheet(
        sheet=sheet,
        corner_offsets=corner_offsets,
        homography=compute_distortion_homography(width, height, corner_offsets),
        gray_image=gray_image,
        colored_image=colored_image,
        response=read_sheet_response(sheet, gray_image, colored_image),
    )


def create_sheet_rng(
    seed: int, sheet_index: int, copy_index: int
) -> np.random.Generator:
    """Per-copy streams keep each distortion stable when sheets are added or filtered."""
    return np.random.default_rng([seed, sheet_index, copy_index])


def generate_distorted_sheets(
    sheets: Sequence[AlignedSheet],
    copies_per_sheet: int,
    seed: int,
    max_corner_shift_px: float | None,
    max_shift_fraction: float = DEFAULT_MAX_SHIFT_FRACTION,
) -> list[DistortedSheet]:
    distorted: list[DistortedSheet] = []
    for sheet_index, sheet in enumerate(sheets):
        max_shift = resolve_max_corner_shift_px(
            sheet.gray_image.shape, max_corner_shift_px, max_shift_fraction
        )
        distorted.extend(
            create_distorted_sheet(
                sheet, create_sheet_rng(seed, sheet_index, copy_index), max_shift
            )
            for copy_index in range(copies_per_sheet)
        )
    return distorted


def generate_evaluation_sheets(
    sheets: Sequence[AlignedSheet],
    total_count: int,
    seed: int,
    max_shift_fraction: float,
) -> list[DistortedSheet]:
    """Exactly total_count distortions, cycling through sheets so each gets an equal share."""
    distorted: list[DistortedSheet] = []
    for distortion_index in range(total_count):
        sheet_index, copy_index = (
            distortion_index % len(sheets),
            distortion_index // len(sheets),
        )
        sheet = sheets[sheet_index]
        max_shift = resolve_max_corner_shift_px(
            sheet.gray_image.shape, None, max_shift_fraction
        )
        distorted.append(
            create_distorted_sheet(
                sheet, create_sheet_rng(seed, sheet_index, copy_index), max_shift
            )
        )
    return distorted


def build_distortion_label(distorted: DistortedSheet) -> dict[str, Any]:
    sheet = distorted.sheet
    return {
        "source_image": str(sheet.image_path),
        "template": str(sheet.template_path),
        "config": None if sheet.config_path is None else str(sheet.config_path),
        "image_shape": list(sheet.gray_image.shape[:2]),
        "corner_offsets_px": distorted.corner_offsets.tolist(),
        "homography": distorted.homography.tolist(),
        "max_corner_shift_px": float(
            np.linalg.norm(distorted.corner_offsets, axis=1).max()
        ),
        "response": sheet.response,
        "distorted_response": distorted.response,
        "classical_read_matches": distorted.classical_read_matches,
    }


def format_distortion_name(distorted: DistortedSheet, index: int) -> str:
    sheet = distorted.sheet
    stem = f"{sheet.sample_dir.as_posix()}__{sheet.image_path.stem}__{index:04d}"
    return UNSAFE_NAME_CHARACTERS.sub("_", stem)


def save_distorted_sheets(
    distorted_sheets: Sequence[DistortedSheet], output_dir: Path
) -> list[dict[str, Any]]:
    """Writes images/<name>.png and labels/<name>.json; returns the labels."""
    images_dir, labels_dir = output_dir / "images", output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    for index, distorted in enumerate(distorted_sheets):
        name = format_distortion_name(distorted, index)
        image_path = images_dir / f"{name}.png"
        cv2.imwrite(str(image_path), distorted.gray_image)
        label = {**build_distortion_label(distorted), "image": str(image_path)}
        (labels_dir / f"{name}.json").write_text(json.dumps(label, indent=2))
        labels.append(label)
    return labels


def compute_tolerance_sweep(
    sheets: Sequence[AlignedSheet],
    shift_fractions: Sequence[float],
    copies_per_sheet: int,
    seed: int,
) -> list[dict[str, float]]:
    """Classical full-sheet and per-field match rates as the max corner shift grows."""
    rows = []
    for shift_fraction in shift_fractions:
        distorted_sheets = generate_distorted_sheets(
            sheets, copies_per_sheet, seed, None, shift_fraction
        )
        rows.append(
            {
                "max_shift_fraction": shift_fraction,
                "median_max_shift_px": float(
                    np.median(
                        [
                            resolve_max_corner_shift_px(
                                sheet.gray_image.shape, None, shift_fraction
                            )
                            for sheet in sheets
                        ]
                    )
                ),
                "sheet_count": len(distorted_sheets),
                "sheet_match_rate": float(
                    np.mean(
                        [
                            distorted.classical_read_matches
                            for distorted in distorted_sheets
                        ]
                    )
                ),
                "field_match_rate": float(
                    np.mean(
                        [
                            compute_field_match_rate(
                                distorted.sheet.response, distorted.response
                            )
                            for distorted in distorted_sheets
                        ]
                    )
                ),
            }
        )
    return rows
