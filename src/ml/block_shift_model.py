# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Tiny CNN: page zone + alignment-image zone -> (dx, dy) in [-1, 1] * max_shift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from src.algorithm.template.alignment.alignment_zone import AlignmentZone
from src.ml.block_shift_constants import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_MAX_SHIFT_PX,
    LOSS_CURVE_SHOW_IMAGE_LEVEL,
)
from src.ml.block_shift_training import (
    BlockShiftTrainingPair,
    stack_block_shift_model_input,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch
    from cv2.typing import MatLike


@dataclass
class BlockShiftTrainingSettings:
    steps: int = 200
    batch_size: int = 8
    learning_rate: float = 2e-3
    input_size: int = DEFAULT_INPUT_SIZE
    max_shift_px: float = DEFAULT_MAX_SHIFT_PX
    seed: int = 0
    eval_every: int = 25
    ema_alpha: float = 0.1
    eval_batch_size: int = 32


@dataclass
class BlockShiftTrainingHistory:
    losses: list[float] = field(default_factory=list)
    smoothed_losses: list[float] = field(default_factory=list)
    eval_steps: list[int] = field(default_factory=list)
    eval_losses: list[float] = field(default_factory=list)


def build_block_shift_model(in_channels: int = 2) -> torch.nn.Module:
    """Three-stride CNN; capacity matters more than photometry on this task."""
    from torch import nn  # noqa: PLC0415

    return nn.Sequential(
        nn.Conv2d(in_channels, 32, 5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 2),
        nn.Tanh(),
    )


def prepare_block_shift_inference_input(
    page_zone_gray: MatLike,
    reference_zone_gray: MatLike,
    *,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> np.ndarray:
    height, width = page_zone_gray.shape[:2]
    pair = BlockShiftTrainingPair(
        page_crop=page_zone_gray,
        reference_crop=reference_zone_gray,
        shift_xy=(0, 0),
        zone=AlignmentZone(0, 0, width, height),
    )
    return stack_block_shift_model_input(pair, input_size=input_size)


def _batch_from_pairs(
    pairs: Sequence[BlockShiftTrainingPair],
    *,
    input_size: int,
    max_shift_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    inputs = [
        stack_block_shift_model_input(pair, input_size=input_size) for pair in pairs
    ]
    # Require reference channel for this model.
    stacked = []
    for array in inputs:
        if array.shape[0] == 1:
            padded = np.concatenate([array, np.zeros_like(array)], axis=0).astype(
                np.float32
            )
            stacked.append(padded)
        else:
            stacked.append(array)
    targets = np.asarray(
        [
            [
                pair.shift_xy[0] / max_shift_px,
                pair.shift_xy[1] / max_shift_px,
            ]
            for pair in pairs
        ],
        dtype=np.float32,
    )
    return np.stack(stacked), targets


def _mean_abs_error_on_pairs(  # noqa: PLR0913
    model: torch.nn.Module,
    pairs: Sequence[BlockShiftTrainingPair],
    *,
    input_size: int,
    max_shift_px: float,
    batch_size: int,
    rng: np.random.Generator,
) -> float:
    import torch  # noqa: PLC0415

    if not pairs:
        return 0.0
    indices = rng.integers(0, len(pairs), size=min(batch_size, len(pairs)))
    batch_pairs = [pairs[int(index)] for index in indices]
    inputs_np, targets_np = _batch_from_pairs(
        batch_pairs, input_size=input_size, max_shift_px=max_shift_px
    )
    with torch.no_grad():
        prediction = model(torch.from_numpy(inputs_np))
        loss = (prediction - torch.from_numpy(targets_np)).abs().mean()
    return float(loss.item())


def train_block_shift_model(
    pairs: Sequence[BlockShiftTrainingPair],
    settings: BlockShiftTrainingSettings,
    *,
    eval_pairs: Sequence[BlockShiftTrainingPair] | None = None,
) -> tuple[torch.nn.Module, BlockShiftTrainingHistory]:
    import torch  # noqa: PLC0415

    if not pairs:
        msg = "train_block_shift_model requires at least one training pair"
        raise ValueError(msg)
    torch.manual_seed(settings.seed)
    rng = np.random.default_rng(settings.seed)
    eval_rng = np.random.default_rng(settings.seed + 1)
    model = build_block_shift_model(in_channels=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = BlockShiftTrainingHistory()
    held_out = list(eval_pairs) if eval_pairs else []
    ema: float | None = None
    model.train()
    for step in range(settings.steps):
        indices = rng.integers(0, len(pairs), size=min(settings.batch_size, len(pairs)))
        batch_pairs = [pairs[int(index)] for index in indices]
        inputs_np, targets_np = _batch_from_pairs(
            batch_pairs,
            input_size=settings.input_size,
            max_shift_px=settings.max_shift_px,
        )
        inputs = torch.from_numpy(inputs_np)
        targets = torch.from_numpy(targets_np)
        prediction = model(inputs)
        loss = (prediction - targets).abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step_loss = float(loss.item())
        history.losses.append(step_loss)
        if ema is None:
            ema = step_loss
        else:
            ema = settings.ema_alpha * step_loss + (1.0 - settings.ema_alpha) * ema
        history.smoothed_losses.append(float(ema))
        step_number = step + 1
        if (
            held_out
            and settings.eval_every > 0
            and step_number % settings.eval_every == 0
        ):
            model.eval()
            eval_loss = _mean_abs_error_on_pairs(
                model,
                held_out,
                input_size=settings.input_size,
                max_shift_px=settings.max_shift_px,
                batch_size=settings.eval_batch_size,
                rng=eval_rng,
            )
            history.eval_steps.append(step_number)
            history.eval_losses.append(eval_loss)
            model.train()
    model.eval()
    return model, history


@dataclass(frozen=True)
class BlockShiftPredictOptions:
    max_displacement: int
    input_size: int
    max_shift_px: float


def predict_block_shift_xy(
    model: torch.nn.Module,
    page_zone_gray: MatLike,
    reference_zone_gray: MatLike,
    options: BlockShiftPredictOptions,
) -> tuple[int, int]:
    import torch  # noqa: PLC0415

    model_input = torch.from_numpy(
        prepare_block_shift_inference_input(
            page_zone_gray, reference_zone_gray, input_size=options.input_size
        )[None]
    )
    with torch.no_grad():
        normalized = model(model_input)[0].numpy()
    scale = min(float(options.max_displacement), options.max_shift_px)
    dx = int(
        np.clip(
            np.rint(normalized[0] * scale),
            -options.max_displacement,
            options.max_displacement,
        )
    )
    dy = int(
        np.clip(
            np.rint(normalized[1] * scale),
            -options.max_displacement,
            options.max_displacement,
        )
    )
    return dx, dy


def maybe_save_block_shift_loss_curve(  # noqa: PLR0913
    losses: Sequence[float],
    path: Path,
    *,
    show_image_level: int,
    smoothed_losses: Sequence[float] | None = None,
    eval_steps: Sequence[int] | None = None,
    eval_losses: Sequence[float] | None = None,
) -> Path | None:
    """Plot and save the training loss curve when show_image_level > 4."""
    if show_image_level <= LOSS_CURVE_SHOW_IMAGE_LEVEL or not losses:
        return None
    from matplotlib import pyplot as plt  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(
        range(1, len(losses) + 1),
        list(losses),
        color="#9ecae1",
        linewidth=1.0,
        alpha=0.7,
        label="batch MAE",
    )
    if smoothed_losses and len(smoothed_losses) == len(losses):
        axis.plot(
            range(1, len(smoothed_losses) + 1),
            list(smoothed_losses),
            color="#1f77b4",
            linewidth=1.8,
            label="EMA",
        )
    if eval_steps and eval_losses and len(eval_steps) == len(eval_losses):
        axis.plot(
            list(eval_steps),
            list(eval_losses),
            color="#d62728",
            linewidth=1.8,
            marker="o",
            markersize=3,
            label="eval batch",
        )
    axis.set_xlabel("training step")
    axis.set_ylabel("MAE (normalized dx,dy)")
    axis.set_title("Block-shift training loss")
    axis.grid(visible=True, alpha=0.3)
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path


def save_block_shift_weights(
    model: torch.nn.Module, path: Path, metadata: dict[str, Any]
) -> None:
    import torch  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_block_shift_weights(path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    import torch  # noqa: PLC0415

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_block_shift_model(in_channels=2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["metadata"]
