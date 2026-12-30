# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

r"""Train the optional block-shift corrector on a template with gray_alignment_image.

Hard curriculum (default): full maxDisplacement disk + bubble-scaled shifts + light
JPEG/blur on the page crop. Metrics are vs known synthetic labels only (not SIFT).

Usage (from repo root):
    uv run python scripts/train_block_shift_corrector.py \
        --sample-dir samples/experimental/2-template-shifts/alignment
    uv run python scripts/train_block_shift_corrector.py \
        --sample-dir samples/experimental/2-template-shifts/alignment \
        --weights outputs/ml/block_shift_corrector/model.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dotmap import DotMap

from src.algorithm.template.template import Template
from src.ml.block_shift_constants import (
    BLOCK_SHIFT_ARCHITECTURE_NAME,
    DEFAULT_BUBBLE_SIZE_PX,
)
from src.ml.block_shift_model import (
    BlockShiftPredictOptions,
    BlockShiftTrainingSettings,
    load_block_shift_weights,
    maybe_save_block_shift_loss_curve,
    predict_block_shift_xy,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import (
    BlockShiftTemplateLayout,
    BlockShiftTrainingPair,
    iter_block_shift_training_pairs,
    resolve_holdout_probe_index,
    sample_block_shift_curriculum,
    sample_shift_xy_uniform,
)

if TYPE_CHECKING:
    from cv2.typing import MatLike
    from torch import nn
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.sheet_context import SheetContext


def parse_arguments() -> argparse.Namespace:
    defaults = BlockShiftTrainingSettings()
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().splitlines()[0]
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=Path("samples/experimental/2-template-shifts/alignment"),
        help="Folder with template.json, reference.png, and at least one OMR image",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/ml/block_shift_corrector"),
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Skip training; evaluate these weights instead",
    )
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--input-size", type=int, default=defaults.input_size)
    parser.add_argument("--max-shift-px", type=float, default=None)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--train-shift-count",
        type=int,
        default=48,
        help="Distinct synthetic shifts in the hard train curriculum",
    )
    parser.add_argument(
        "--eval-shift-count",
        type=int,
        default=24,
        help="Held-out uniform shifts for label MAE (no photometry)",
    )
    parser.add_argument(
        "--no-photometry",
        action="store_true",
        help="Disable JPEG/blur on training page crops",
    )
    parser.add_argument(
        "--page-glob",
        type=str,
        default="omr*",
        help="Glob under sample-dir for the page image used to build pairs",
    )
    parser.add_argument(
        "--show-image-level",
        type=int,
        default=0,
        help="When > 4, save loss_curve.png under --output-dir",
    )
    parser.add_argument(
        "--holdout-index",
        type=int,
        default=None,
        help="Page index excluded from training (default: last when 2+ pages)",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Train on every matched page",
    )
    parser.add_argument(
        "--no-reference-page",
        action="store_true",
        help="Skip synthetic pairs built from reference.png as the page",
    )
    return parser.parse_args()


def _list_pages(sample_dir: Path, page_glob: str) -> list[Path]:
    matches = sorted(sample_dir.glob(page_glob))
    if not matches:
        msg = f"no page images matching {page_glob!r} under {sample_dir}"
        raise FileNotFoundError(msg)
    return matches


def _median_bubble_size_px(layout: BlockShiftTemplateLayout) -> int:
    sizes: list[float] = []
    for field_block in layout.field_blocks:
        dims = getattr(field_block, "bubble_dimensions", None)
        if dims is None:
            continue
        sizes.extend([float(dims[0]), float(dims[1])])
    if not sizes:
        return DEFAULT_BUBBLE_SIZE_PX
    return round(float(np.median(sizes)))


def _load_layout_and_images(
    sample_dir: Path, page_path: Path
) -> tuple[BlockShiftTemplateLayout, MatLike, MatLike, float]:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    template = Template(sample_dir / "template.json", tuning)
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, tuning)
    page_gray, _colored, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(page_path, tuning), raw_gray, raw_colored
    )
    reference = file_template.alignment.get("gray_alignment_image")
    if reference is None:
        msg = (
            f"{sample_dir / 'template.json'} has no gray_alignment_image; "
            "set alignment.referenceImage"
        )
        raise ValueError(msg)
    page_resized, reference_resized = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_gray, reference
    )
    max_displacement = float(file_template.alignment["maxDisplacement"])
    layout = BlockShiftTemplateLayout(
        margins=file_template.alignment["margins"],
        max_displacement=int(max_displacement),
        field_blocks=file_template.field_blocks,
    )
    return layout, page_resized, reference_resized, max_displacement


def _build_pairs(
    layout: BlockShiftTemplateLayout,
    page_gray: MatLike,
    reference_gray: MatLike,
    shifts: list[tuple[int, int]],
    *,
    photometric_rng: np.random.Generator | None,
) -> list[BlockShiftTrainingPair]:
    pairs: list[BlockShiftTrainingPair] = []
    for shift in shifts:
        shift_rng = None
        if photometric_rng is not None:
            # Fresh stream per shift so photometry stays diverse.
            shift_rng = np.random.default_rng(
                int(photometric_rng.integers(0, 2**31 - 1))
            )
        pairs.extend(
            iter_block_shift_training_pairs(
                page_gray=page_gray,
                reference_gray=reference_gray,
                layout=layout,
                shift_xy=shift,
                photometric_rng=shift_rng,
            )
        )
    return pairs


def _held_out_eval_shifts(
    *,
    max_displacement: int,
    count: int,
    train_shifts: list[tuple[int, int]],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    train_set = set(train_shifts)
    eval_shifts: list[tuple[int, int]] = []
    attempts = 0
    while len(eval_shifts) < count and attempts < count * 40:
        attempts += 1
        candidate = sample_shift_xy_uniform(max_displacement=max_displacement, rng=rng)
        if candidate in train_set or candidate in eval_shifts:
            continue
        eval_shifts.append(candidate)
    if len(eval_shifts) < count:
        # Square is small; allow reuse outside the train set only.
        while len(eval_shifts) < count:
            candidate = sample_shift_xy_uniform(
                max_displacement=max_displacement, rng=rng
            )
            if candidate not in train_set:
                eval_shifts.append(candidate)
    return eval_shifts


def _label_metrics(
    model: nn.Module,
    pairs: list[BlockShiftTrainingPair],
    *,
    input_size: int,
    max_shift_px: float,
) -> dict[str, float]:
    if not pairs:
        return {
            "count": 0.0,
            "mean_abs_manhattan_px": 0.0,
            "within_1px": 0.0,
            "within_2px": 0.0,
            "within_bubble_half": 0.0,
        }
    errors: list[float] = []
    within_1 = 0
    within_2 = 0
    for pair in pairs:
        if pair.reference_crop is None:
            continue
        predicted = predict_block_shift_xy(
            model,
            pair.page_crop,
            pair.reference_crop,
            BlockShiftPredictOptions(
                max_displacement=int(max_shift_px),
                input_size=input_size,
                max_shift_px=max_shift_px,
            ),
        )
        err = abs(predicted[0] - pair.shift_xy[0]) + abs(
            predicted[1] - pair.shift_xy[1]
        )
        errors.append(float(err))
        if err <= 1:
            within_1 += 1
        if err <= 2:
            within_2 += 1
    count = len(errors)
    mean_err = sum(errors) / max(count, 1)
    return {
        "count": float(count),
        "mean_abs_manhattan_px": mean_err,
        "within_1px": within_1 / max(count, 1),
        "within_2px": within_2 / max(count, 1),
    }


def main() -> None:  # noqa: PLR0915
    arguments = parse_arguments()
    logger.set_log_levels(
        {"debug": False, "info": False, "warning": False, "error": False}
    )
    page_paths = _list_pages(arguments.sample_dir, arguments.page_glob)
    layouts_and_images = [
        _load_layout_and_images(arguments.sample_dir, page_path)
        for page_path in page_paths
    ]
    layout, _page0, _ref0, template_max = layouts_and_images[0]
    max_shift_px = (
        float(arguments.max_shift_px)
        if arguments.max_shift_px is not None
        else template_max
    )
    max_displacement = int(max_shift_px)
    bubble_size = _median_bubble_size_px(layout)
    rng = np.random.default_rng(arguments.seed)
    train_shifts = sample_block_shift_curriculum(
        max_displacement=max_displacement,
        bubble_size_px=bubble_size,
        count=arguments.train_shift_count,
        rng=rng,
    )
    eval_shifts = _held_out_eval_shifts(
        max_displacement=max_displacement,
        count=arguments.eval_shift_count,
        train_shifts=train_shifts,
        rng=rng,
    )
    photo_rng = (
        None if arguments.no_photometry else np.random.default_rng(arguments.seed + 17)
    )
    holdout_index = (
        None
        if arguments.no_holdout
        else resolve_holdout_probe_index(
            len(page_paths), requested=arguments.holdout_index
        )
    )
    train_pairs: list[BlockShiftTrainingPair] = []
    eval_pairs: list[BlockShiftTrainingPair] = []
    train_page_names: list[str] = []
    for index, (page_layout, page_gray, reference_gray, _tmax) in enumerate(
        layouts_and_images
    ):
        page_photo = None
        if photo_rng is not None:
            page_photo = np.random.default_rng(int(photo_rng.integers(0, 2**31 - 1)))
        # Held-out page still contributes to label-MAE eval pairs.
        eval_pairs.extend(
            _build_pairs(
                page_layout,
                page_gray,
                reference_gray,
                eval_shifts,
                photometric_rng=None,
            )
        )
        if index == holdout_index:
            continue
        train_page_names.append(page_paths[index].name)
        train_pairs.extend(
            _build_pairs(
                page_layout,
                page_gray,
                reference_gray,
                train_shifts,
                photometric_rng=page_photo,
            )
        )
        if not arguments.no_reference_page:
            ref_photo = None
            if photo_rng is not None:
                ref_photo = np.random.default_rng(int(photo_rng.integers(0, 2**31 - 1)))
            train_pairs.extend(
                _build_pairs(
                    page_layout,
                    reference_gray,
                    reference_gray,
                    train_shifts,
                    photometric_rng=ref_photo,
                )
            )
    if not train_pairs:
        msg = "no training pairs after holdout; pass --no-holdout or more pages"
        raise ValueError(msg)
    train_manhattans = [abs(dx) + abs(dy) for dx, dy in train_shifts]
    holdout_name = None if holdout_index is None else page_paths[holdout_index].name
    print(
        f"Built {len(train_pairs)} train pairs from {train_page_names} "
        f"(holdout={holdout_name}, reference_page={not arguments.no_reference_page}, "
        f"{len(train_shifts)} shifts, manh max={max(train_manhattans)}, "
        f"photometry={photo_rng is not None}) and {len(eval_pairs)} eval pairs "
        f"(max_shift_px={max_shift_px}, bubble≈{bubble_size}px)"
    )

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    if arguments.weights is not None:
        model, metadata = load_block_shift_weights(arguments.weights)
        input_size = int(metadata.get("input_size", arguments.input_size))
        max_shift_px = float(metadata.get("max_shift_px", max_shift_px))
    else:
        settings = BlockShiftTrainingSettings(
            steps=arguments.steps,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            input_size=arguments.input_size,
            max_shift_px=max_shift_px,
            seed=arguments.seed,
        )
        model, history = train_block_shift_model(
            train_pairs, settings, eval_pairs=eval_pairs
        )
        loss_curve = maybe_save_block_shift_loss_curve(
            history.losses,
            arguments.output_dir / "loss_curve.png",
            show_image_level=arguments.show_image_level,
            smoothed_losses=history.smoothed_losses,
            eval_steps=history.eval_steps,
            eval_losses=history.eval_losses,
        )
        metadata = {
            "input_size": settings.input_size,
            "max_shift_px": settings.max_shift_px,
            "steps": settings.steps,
            "batch_size": settings.batch_size,
            "train_pairs": len(train_pairs),
            "train_shift_count": len(train_shifts),
            "bubble_size_px": bubble_size,
            "photometry": photo_rng is not None,
            "pages": [str(path) for path in page_paths],
            "architecture": BLOCK_SHIFT_ARCHITECTURE_NAME,
            "final_loss": history.losses[-1] if history.losses else None,
            "sample_dir": str(arguments.sample_dir),
            "loss_curve": None if loss_curve is None else str(loss_curve),
        }
        weights_path = arguments.output_dir / "model.pt"
        save_block_shift_weights(model, weights_path, metadata)
        print(f"Wrote {weights_path} (final loss {metadata['final_loss']})")
        if loss_curve is not None:
            print(f"Wrote {loss_curve}")
        input_size = settings.input_size

    train_metrics = _label_metrics(
        model, train_pairs, input_size=input_size, max_shift_px=max_shift_px
    )
    eval_metrics = _label_metrics(
        model, eval_pairs, input_size=input_size, max_shift_px=max_shift_px
    )
    report: dict[str, Any] = {
        "model": metadata,
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "train_shifts": [list(shift) for shift in train_shifts],
        "eval_shifts": [list(shift) for shift in eval_shifts],
        "oracle": "synthetic_labels_only",
    }
    report_path = arguments.output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        "train: MAE={mean:.3f}px  ≤1px={w1:.1%}  ≤2px={w2:.1%}  (n={n:.0f})\n"
        "eval:  MAE={emean:.3f}px  ≤1px={ew1:.1%}  ≤2px={ew2:.1%}  (n={en:.0f})\n"
        "report={path}".format(
            mean=train_metrics["mean_abs_manhattan_px"],
            w1=train_metrics["within_1px"],
            w2=train_metrics["within_2px"],
            n=train_metrics["count"],
            emean=eval_metrics["mean_abs_manhattan_px"],
            ew1=eval_metrics["within_1px"],
            ew2=eval_metrics["within_2px"],
            en=eval_metrics["count"],
            path=report_path,
        )
    )


if __name__ == "__main__":
    main()
