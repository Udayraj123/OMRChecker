# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Train the corner-drift corrector on some sheet designs, evaluate on held-out ones.

Usage (from repo root):
    uv run python scripts/train_geometry_corrector.py
    uv run python scripts/train_geometry_corrector.py --weights outputs/ml/geometry_corrector/model.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.ml.distortion import (
    generate_evaluation_sheets,
    save_distorted_sheets,
)
from src.ml.geometry_corrector import (
    CORRECTION_MODES,
    CorrectorTrainingSettings,
    build_training_base,
    evaluate_geometry_correction,
    load_model_weights,
    save_model_weights,
    summarize_correction_rows,
    train_corner_drift_model,
)
from src.ml.sample_sheets import (
    AlignedSheet,
    collect_sample_directories,
    draw_scan_box_mask,
    get_sheet_design_key,
    load_aligned_sheets,
    split_sheets_by_design,
)
from src.utils.logger import logger


def parse_arguments() -> argparse.Namespace:
    defaults = CorrectorTrainingSettings()
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().splitlines()[0]
    )
    parser.add_argument("--samples-root", type=Path, default=Path("samples"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ml/geometry_corrector")
    )
    parser.add_argument(
        "--weights", type=Path, help="Skip training; load these weights"
    )
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument(
        "--train-max-shift-fraction", type=float, default=defaults.max_shift_fraction
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--eval-count", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument(
        "--eval-shift-fractions",
        type=str,
        default="0.01,0.03",
        help="Comma-separated max corner shifts (fraction of shorter side) to evaluate",
    )
    parser.add_argument("--refinement-steps", type=int, default=1)
    return parser.parse_args()


def load_all_sheets(samples_root: Path) -> list[AlignedSheet]:
    return [
        sheet
        for sample_dir in collect_sample_directories(samples_root)
        for sheet in load_aligned_sheets(sample_dir)
    ]


def describe_split(sheets: list[AlignedSheet]) -> dict[str, list[str]]:
    designs: dict[str, list[str]] = {}
    for sheet in sheets:
        designs.setdefault(get_sheet_design_key(sheet), [])
        sample_dir = sheet.sample_dir.as_posix()
        if sample_dir not in designs[get_sheet_design_key(sheet)]:
            designs[get_sheet_design_key(sheet)].append(sample_dir)
    return designs


def train_or_load_model(
    arguments: argparse.Namespace, training_sheets: list[AlignedSheet]
) -> tuple[torch.nn.Module, dict]:
    if arguments.weights is not None:
        return load_model_weights(arguments.weights)
    settings = CorrectorTrainingSettings(
        steps=arguments.steps,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        max_shift_fraction=arguments.train_max_shift_fraction,
        seed=arguments.seed,
    )
    bases = [
        build_training_base(
            sheet.gray_image,
            draw_scan_box_mask(
                sheet.file_template, (settings.input_size, settings.input_size)
            ),
            settings.input_size,
        )
        for sheet in training_sheets
    ]
    model, history = train_corner_drift_model(bases, settings)
    tail = history.losses[-100:]
    metadata = {
        "input_size": settings.input_size,
        "steps": settings.steps,
        "batch_size": settings.batch_size,
        "training_base_images": len(bases),
        "synthetic_training_images": settings.steps * settings.batch_size,
        "train_max_shift_fraction": settings.max_shift_fraction,
        "training_seconds": history.seconds,
        "final_loss": sum(tail) / max(len(tail), 1),
    }
    print(
        f"Trained {settings.steps} steps x {settings.batch_size} on {len(bases)} base "
        f"images in {history.seconds:.0f}s (final loss {metadata['final_loss']:.4f})"
    )
    save_model_weights(model, arguments.output_dir / "model.pt", metadata)
    return model, metadata


def print_evaluation_table(summaries: dict[str, dict[str, float]]) -> None:
    print(
        "| max shift | images | corner error before / after (mean, median px) "
        "| layout-point error before / after (mean, median px) |"
    )
    print("|---|---|---|---|")
    for shift, summary in summaries.items():
        cells = [
            f"{summary[f'mean_{prefix}before_px']:.2f}, "
            f"{summary[f'median_{prefix}before_px']:.2f} / "
            f"{summary[f'mean_{prefix}after_px']:.2f}, "
            f"{summary[f'median_{prefix}after_px']:.2f}"
            for prefix in ("error_", "layout_error_")
        ]
        print(f"| {shift} | {summary['image_count']:.0f} | {cells[0]} | {cells[1]} |")
    print("\n| max shift | read | " + " | ".join(CORRECTION_MODES) + " |")
    print("|---|---|" + "---|" * len(CORRECTION_MODES))
    for shift, summary in summaries.items():
        for read_kind, number_format in (("field", ".1%"), ("sheet", ".0%")):
            cells = " | ".join(
                format(summary[f"{read_kind}_match_{mode}"], number_format)
                for mode in CORRECTION_MODES
            )
            print(f"| {shift} | {read_kind} | {cells} |")


def main() -> None:
    arguments = parse_arguments()
    logger.set_log_levels(
        {"debug": False, "info": False, "warning": False, "error": False}
    )
    torch.set_num_threads(os.cpu_count() or 1)
    started = time.monotonic()
    sheets = load_all_sheets(arguments.samples_root)
    training_sheets, holdout_sheets = split_sheets_by_design(
        sheets, arguments.holdout_fraction, arguments.seed
    )
    split = {
        "training": describe_split(training_sheets),
        "evaluation": describe_split(holdout_sheets),
    }
    print(
        f"Loaded {len(sheets)} aligned images in {time.monotonic() - started:.0f}s: "
        f"{len(training_sheets)} training, {len(holdout_sheets)} held out"
    )
    print(json.dumps(split["evaluation"], indent=2))

    model, metadata = train_or_load_model(arguments, training_sheets)

    summaries: dict[str, dict[str, float]] = {}
    per_image: dict[str, list[dict]] = {}
    for shift_text in arguments.eval_shift_fractions.split(","):
        distorted_sheets = generate_evaluation_sheets(
            holdout_sheets, arguments.eval_count, arguments.eval_seed, float(shift_text)
        )
        save_distorted_sheets(
            distorted_sheets, arguments.output_dir / f"eval_shift_{shift_text}"
        )
        rows = evaluate_geometry_correction(
            model, distorted_sheets, arguments.refinement_steps, metadata["input_size"]
        )
        per_image[shift_text] = rows
        summaries[shift_text] = summarize_correction_rows(rows)

    print_evaluation_table(summaries)
    report_path = arguments.output_dir / "evaluation_report.json"
    report_path.write_text(
        json.dumps(
            {
                "model": metadata,
                "split": split,
                "refinement_steps": arguments.refinement_steps,
                "summaries": summaries,
                "per_image": per_image,
                "total_seconds": time.monotonic() - started,
            },
            indent=2,
        )
    )
    print(f"Wrote {report_path} in {time.monotonic() - started:.0f}s")


if __name__ == "__main__":
    main()
