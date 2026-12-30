# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Tiny fully convolutional net that estimates the corner drift of an aligned page.

Input channels: the (possibly drifted) aligned page and the template scan-box mask. The
net predicts a coarse displacement field over the mask; a homography fitted to it gives
the corner drift. torch is imported only when used.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from src.ml.distortion import (
    build_image_corners,
    compute_corner_error_px,
    compute_distortion_homography,
    compute_field_match_rate,
    generate_corner_offsets,
    warp_with_corner_offsets,
)
from src.ml.sample_sheets import draw_scan_box_mask, read_sheet_response

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch
    from cv2.typing import MatLike

    from src.ml.distortion import DistortedSheet

MODEL_INPUT_SIZE = 256
FLOW_GRID_STRIDE = 8
OFFSET_SCALE_FRACTION = 0.05
MINIMUM_TRAINING_SHIFT_FRACTION = 0.002
MINIMUM_CROP_FRACTION = 0.6
MASK_DILATION_PIXELS = 5
HOMOGRAPHY_RANSAC_THRESHOLD = 1.0
MINIMUM_FIT_POINTS = 8


@dataclass
class CorrectorTrainingSettings:
    steps: int = 4000
    batch_size: int = 16
    learning_rate: float = 2e-3
    max_shift_fraction: float = 0.045
    input_size: int = MODEL_INPUT_SIZE
    seed: int = 0


@dataclass
class CorrectorTrainingBase:
    """An undistorted aligned page and its layout mask, both at the model resolution."""

    page_image: np.ndarray
    layout_mask: np.ndarray


@dataclass
class CorrectorTrainingHistory:
    losses: list[float] = field(default_factory=list)
    seconds: float = 0.0


def build_corner_drift_model() -> torch.nn.Module:
    """Stride-8 flow head; dilated convs give a ~110 px receptive field at 256 px input."""
    from torch import nn  # noqa: PLC0415

    def build_conv_block(
        in_channels: int, out_channels: int, kernel: int, stride: int, dilation: int
    ) -> list[nn.Module]:
        padding = dilation * (kernel - 1) // 2
        return [
            nn.Conv2d(
                in_channels, out_channels, kernel, stride, padding, dilation=dilation
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        ]

    return nn.Sequential(
        *build_conv_block(2, 24, 5, 2, 1),
        *build_conv_block(24, 48, 3, 2, 1),
        *build_conv_block(48, 64, 3, 2, 1),
        *build_conv_block(64, 64, 3, 1, 2),
        *build_conv_block(64, 64, 3, 1, 4),
        nn.Conv2d(64, 2, 1),
    )


def prepare_model_input(
    gray_image: MatLike, layout_mask: MatLike, input_size: int = MODEL_INPUT_SIZE
) -> np.ndarray:
    """Returns float32 (2, input_size, input_size): standardized page, mask in [0, 1]."""
    page = cv2.resize(
        gray_image, (input_size, input_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    page = (page - page.mean()) / (page.std() + 1e-6)
    mask = cv2.resize(
        np.asarray(layout_mask, dtype=np.float32),
        (input_size, input_size),
        interpolation=cv2.INTER_AREA,
    )
    mask = mask / max(float(mask.max()), 1.0)
    return np.stack([page, mask]).astype(np.float32)


def build_flow_grid_points(input_size: int) -> np.ndarray:
    """(G*G, 2) cell centers of the flow grid in input pixels, row-major."""
    grid_side = input_size // FLOW_GRID_STRIDE
    centers = np.arange(grid_side) * FLOW_GRID_STRIDE + (FLOW_GRID_STRIDE - 1) / 2
    grid_x, grid_y = np.meshgrid(centers, centers)
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float32)


def compute_valid_flow_cells(layout_mask: MatLike, input_size: int) -> np.ndarray:
    """Boolean (G, G): cells near expected scan boxes, where the page has content to match."""
    mask = cv2.resize(
        np.asarray(layout_mask, dtype=np.uint8),
        (input_size, input_size),
        interpolation=cv2.INTER_NEAREST,
    )
    kernel = np.ones((2 * MASK_DILATION_PIXELS + 1,) * 2, dtype=np.uint8)
    dilated = cv2.dilate((mask > 0).astype(np.uint8), kernel)
    grid_side = input_size // FLOW_GRID_STRIDE
    cell_cover = cv2.resize(
        dilated.astype(np.float32), (grid_side, grid_side), interpolation=cv2.INTER_AREA
    )
    return cell_cover > 0


def compute_flow_targets(homography: np.ndarray, input_size: int) -> np.ndarray:
    """(2, G, G) normalized displacement of each grid point under the drift homography."""
    points = build_flow_grid_points(input_size)
    moved = cv2.perspectiveTransform(points[None], homography)[0]
    grid_side = input_size // FLOW_GRID_STRIDE
    flow = (moved - points) / (input_size * OFFSET_SCALE_FRACTION)
    return flow.T.reshape(2, grid_side, grid_side).astype(np.float32)


def fit_drift_homography(
    flow: np.ndarray, valid_cells: np.ndarray, input_size: int
) -> np.ndarray:
    """Robust affine fit (as 3x3) to the flow on valid cells; identity if the fit fails.

    Affine, not a full homography: perspective terms fitted on the mask area alone
    extrapolate wildly to the page corners.
    """
    points = build_flow_grid_points(input_size)
    displacement = flow.reshape(2, -1).T * (input_size * OFFSET_SCALE_FRACTION)
    selected = valid_cells.ravel()
    if selected.sum() < MINIMUM_FIT_POINTS:
        selected = np.ones_like(selected)
    source = points[selected]
    affine, _inliers = cv2.estimateAffine2D(
        source,
        source + displacement[selected],
        method=cv2.RANSAC,
        ransacReprojThreshold=HOMOGRAPHY_RANSAC_THRESHOLD,
    )
    return np.eye(3) if affine is None else np.vstack([affine, [0.0, 0.0, 1.0]])


def augment_layout_pair(
    base: CorrectorTrainingBase, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Joint random crop and flips, so the net sees many more layouts than the samples hold."""
    page, mask = base.page_image, base.layout_mask
    crop_fraction = rng.uniform(MINIMUM_CROP_FRACTION, 1.0)
    start_x, start_y = rng.uniform(0, 1 - crop_fraction, size=2)

    def crop_and_resize(image: np.ndarray) -> np.ndarray:
        side = image.shape[0]
        x_slice = slice(int(start_x * side), int((start_x + crop_fraction) * side))
        y_slice = slice(int(start_y * side), int((start_y + crop_fraction) * side))
        return cv2.resize(image[y_slice, x_slice], (side, side))

    page, mask = crop_and_resize(page), crop_and_resize(mask)
    for axis in (0, 1):
        if rng.random() < 0.5:
            page, mask = np.flip(page, axis), np.flip(mask, axis)
    return np.ascontiguousarray(page), np.ascontiguousarray(mask)


def build_training_base(
    gray_image: MatLike, layout_mask: MatLike, input_size: int = MODEL_INPUT_SIZE
) -> CorrectorTrainingBase:
    return CorrectorTrainingBase(
        page_image=cv2.resize(
            gray_image, (input_size, input_size), interpolation=cv2.INTER_AREA
        ),
        layout_mask=cv2.resize(
            np.asarray(layout_mask, dtype=np.uint8),
            (input_size, input_size),
            interpolation=cv2.INTER_NEAREST,
        ),
    )


def adjust_photometrics(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    contrast, brightness = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
    adjusted = image.astype(np.float32) * contrast + brightness
    adjusted += rng.normal(0, rng.uniform(0, 8), size=adjusted.shape)
    if rng.random() < 0.3:
        adjusted = cv2.GaussianBlur(adjusted, (3, 3), 0)
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def synthesize_training_batch(
    bases: Sequence[CorrectorTrainingBase],
    rng: np.random.Generator,
    settings: CorrectorTrainingSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (inputs, flow targets, valid-cell weights) for random drifts of random bases."""
    inputs, targets, weights = [], [], []
    for base_index in rng.integers(0, len(bases), size=settings.batch_size):
        page, mask = augment_layout_pair(bases[base_index], rng)
        page_side = page.shape[0]
        max_shift = page_side * rng.uniform(
            MINIMUM_TRAINING_SHIFT_FRACTION, settings.max_shift_fraction
        )
        corner_offsets = generate_corner_offsets(rng, page_side, page_side, max_shift)
        drifted = warp_with_corner_offsets(page, corner_offsets)
        page_homography = compute_distortion_homography(
            page_side, page_side, corner_offsets
        )
        inputs.append(
            prepare_model_input(
                adjust_photometrics(drifted, rng), mask, settings.input_size
            )
        )
        targets.append(compute_flow_targets(page_homography, settings.input_size))
        weights.append(compute_valid_flow_cells(mask, settings.input_size))
    return (
        np.stack(inputs),
        np.stack(targets),
        np.stack(weights)[:, None].astype(np.float32),
    )


def train_corner_drift_model(
    bases: Sequence[CorrectorTrainingBase], settings: CorrectorTrainingSettings
) -> tuple[torch.nn.Module, CorrectorTrainingHistory]:
    import torch  # noqa: PLC0415

    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    model = build_corner_drift_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=settings.learning_rate, total_steps=max(settings.steps, 1)
    )
    history = CorrectorTrainingHistory()
    started = time.monotonic()
    model.train()
    for _step in range(settings.steps):
        inputs, targets, weights = (
            torch.from_numpy(array)
            for array in synthesize_training_batch(bases, rng, settings)
        )
        flow_error = (model(inputs) - targets).abs() * weights
        loss = flow_error.sum() / (2 * weights.sum()).clamp(min=1.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        history.losses.append(float(loss.item()))
    history.seconds = time.monotonic() - started
    model.eval()
    return model, history


def predict_corner_offsets(
    model: torch.nn.Module,
    gray_image: MatLike,
    layout_mask: MatLike,
    refinement_steps: int = 1,
    input_size: int = MODEL_INPUT_SIZE,
) -> np.ndarray:
    """Estimated (4, 2) corner drift in pixels; each refinement step re-reads the corrected page."""
    import torch  # noqa: PLC0415

    height, width = gray_image.shape[:2]
    to_input = np.diag([input_size / width, input_size / height, 1.0])
    valid_cells = compute_valid_flow_cells(layout_mask, input_size)
    total_homography = np.eye(3)
    current_image = gray_image
    for _step in range(refinement_steps):
        model_input = torch.from_numpy(
            prepare_model_input(current_image, layout_mask, input_size)[None]
        )
        with torch.no_grad():
            flow = model(model_input)[0].numpy()
        input_homography = fit_drift_homography(flow, valid_cells, input_size)
        total_homography = total_homography @ (
            np.linalg.inv(to_input) @ input_homography @ to_input
        )
        current_image = cv2.warpPerspective(
            gray_image,
            total_homography,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
    corners = build_image_corners(width, height)
    drifted_corners = cv2.perspectiveTransform(corners[None], total_homography)[0]
    return (drifted_corners - corners).astype(np.float32)


def save_model_weights(
    model: torch.nn.Module, path: Path, metadata: dict[str, Any]
) -> None:
    import torch  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_model_weights(path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    import torch  # noqa: PLC0415

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_corner_drift_model()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["metadata"]


CORRECTION_MODES = ("without", "unwarp", "unwarp_oracle", "nudge", "nudge_oracle")


def evaluate_geometry_correction(
    model: torch.nn.Module,
    distorted_sheets: Sequence[DistortedSheet],
    refinement_steps: int = 1,
    input_size: int = MODEL_INPUT_SIZE,
) -> list[dict[str, Any]]:
    """Per image: corner error, and classical reads for each of CORRECTION_MODES.

    unwarp resamples the page with the inverse drift; nudge moves the scan boxes instead;
    the oracle variants use the true drift, bounding what a perfect corrector could reach.
    """
    rows = []
    for distorted in distorted_sheets:
        sheet = distorted.sheet
        layout_mask = draw_scan_box_mask(sheet.file_template, (input_size, input_size))
        predicted_offsets = predict_corner_offsets(
            model, distorted.gray_image, layout_mask, refinement_steps, input_size
        )
        responses = {
            "without": distorted.response,
            "unwarp": read_corrected_response(distorted, predicted_offsets),
            "unwarp_oracle": read_corrected_response(
                distorted, distorted.corner_offsets
            ),
            "nudge": read_nudged_response(distorted, predicted_offsets),
            "nudge_oracle": read_nudged_response(distorted, distorted.corner_offsets),
        }
        no_offsets = np.zeros_like(distorted.corner_offsets)
        row: dict[str, Any] = {
            "source_image": str(sheet.image_path),
            "error_before_px": compute_corner_error_px(
                distorted.corner_offsets, no_offsets
            ),
            "error_after_px": compute_corner_error_px(
                distorted.corner_offsets, predicted_offsets
            ),
            "layout_error_before_px": compute_layout_point_error_px(
                layout_mask, distorted, no_offsets
            ),
            "layout_error_after_px": compute_layout_point_error_px(
                layout_mask, distorted, predicted_offsets
            ),
        }
        for mode, response in responses.items():
            row[f"field_match_{mode}"] = compute_field_match_rate(
                sheet.response, response
            )
            row[f"sheet_match_{mode}"] = response == sheet.response
        rows.append(row)
    return rows


def compute_layout_point_error_px(
    layout_mask: MatLike, distorted: DistortedSheet, predicted_offsets: np.ndarray
) -> float:
    """Mean drift error over flow-grid points near scan boxes, in aligned-image pixels."""
    height, width = distorted.gray_image.shape[:2]
    input_size = layout_mask.shape[0]
    valid_cells = compute_valid_flow_cells(layout_mask, input_size).ravel()
    points = build_flow_grid_points(input_size)[valid_cells] * np.array(
        [width / input_size, height / input_size], dtype=np.float32
    )
    true_points, predicted_points = (
        cv2.perspectiveTransform(
            points[None],
            compute_distortion_homography(width, height, offsets.astype(np.float32)),
        )[0]
        for offsets in (distorted.corner_offsets, predicted_offsets)
    )
    return float(np.linalg.norm(true_points - predicted_points, axis=1).mean())


def read_nudged_response(
    distorted: DistortedSheet, corner_offsets: np.ndarray
) -> dict[str, str]:
    height, width = distorted.gray_image.shape[:2]
    return read_sheet_response(
        distorted.sheet,
        distorted.gray_image,
        distorted.colored_image,
        compute_distortion_homography(width, height, corner_offsets),
    )


def read_corrected_response(
    distorted: DistortedSheet, corner_offsets: np.ndarray
) -> dict[str, str]:
    gray_image = warp_with_corner_offsets(
        distorted.gray_image, corner_offsets, inverse=True
    )
    colored_image = (
        None
        if distorted.colored_image is None
        else warp_with_corner_offsets(
            distorted.colored_image, corner_offsets, inverse=True
        )
    )
    return read_sheet_response(distorted.sheet, gray_image, colored_image)


def summarize_correction_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {"image_count": float(len(rows))}
    for key in (
        "error_before_px",
        "error_after_px",
        "layout_error_before_px",
        "layout_error_after_px",
    ):
        values = [row[key] for row in rows]
        summary[f"mean_{key}"] = float(np.mean(values))
        summary[f"median_{key}"] = float(np.median(values))
    for mode in CORRECTION_MODES:
        for key in (f"field_match_{mode}", f"sheet_match_{mode}"):
            summary[key] = float(np.mean([row[key] for row in rows]))
    return summary
