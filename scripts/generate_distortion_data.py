# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Distort classically aligned sample pages and label them with classical reads.

Usage (from repo root):
    uv run python scripts/generate_distortion_data.py --copies-per-image 5
    uv run python scripts/generate_distortion_data.py --sweep 0.0025,0.005,0.01,0.02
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

from src.ml.distortion import (
    DEFAULT_MAX_SHIFT_FRACTION,
    compute_tolerance_sweep,
    generate_distorted_sheets,
    save_distorted_sheets,
)
from src.ml.sample_sheets import (
    AlignedSheet,
    collect_sample_directories,
    load_aligned_sheets,
)
from src.utils.logger import logger


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().splitlines()[0]
    )
    parser.add_argument("--samples-root", type=Path, default=Path("samples"))
    parser.add_argument(
        "--sample-dir",
        type=Path,
        action="append",
        help="Sample directory with template.json (repeatable; default: all samples)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ml/distortion")
    )
    parser.add_argument("--copies-per-image", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-corner-shift-px",
        type=float,
        default=None,
        help="Absolute max corner shift; overrides --max-shift-fraction",
    )
    parser.add_argument(
        "--max-shift-fraction",
        type=float,
        default=DEFAULT_MAX_SHIFT_FRACTION,
        help="Max corner shift as a fraction of the shorter aligned-image side",
    )
    parser.add_argument("--keep-only-tolerated", action="store_true")
    parser.add_argument(
        "--sweep",
        type=str,
        default=None,
        help="Comma-separated shift fractions: print the tolerance table, save nothing",
    )
    return parser.parse_args()


def load_all_sheets(sample_dirs: list[Path]) -> list[AlignedSheet]:
    sheets: list[AlignedSheet] = []
    for sample_dir in sample_dirs:
        sample_sheets = load_aligned_sheets(sample_dir)
        print(f"{sample_dir}: {len(sample_sheets)} aligned image(s)")
        sheets.extend(sample_sheets)
    return sheets


def print_sweep_table(rows: list[dict[str, float]]) -> None:
    print(
        "| max shift (fraction) | median max shift px | sheets | sheet match | field match |"
    )
    print("|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['max_shift_fraction']:.4f} | {row['median_max_shift_px']:.1f} "
            f"| {row['sheet_count']:.0f} | {row['sheet_match_rate']:.1%} "
            f"| {row['field_match_rate']:.1%} |"
        )


def main() -> None:
    arguments = parse_arguments()
    logger.set_log_levels(
        {"debug": False, "info": False, "warning": False, "error": False}
    )
    started = time.monotonic()
    sample_dirs = arguments.sample_dir or collect_sample_directories(
        arguments.samples_root
    )
    sheets = load_all_sheets(sample_dirs)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    if arguments.sweep is not None:
        fractions = [float(value) for value in arguments.sweep.split(",")]
        rows = compute_tolerance_sweep(
            sheets, fractions, arguments.copies_per_image, arguments.seed
        )
        print_sweep_table(rows)
        sweep_path = arguments.output_dir / "tolerance_sweep.json"
        sweep_path.write_text(json.dumps(rows, indent=2))
        print(f"Wrote {sweep_path} in {time.monotonic() - started:.1f}s")
        return

    distorted_sheets = generate_distorted_sheets(
        sheets,
        arguments.copies_per_image,
        arguments.seed,
        arguments.max_corner_shift_px,
        arguments.max_shift_fraction,
    )
    tolerated = [item for item in distorted_sheets if item.classical_read_matches]
    print(
        f"Classical read tolerated {len(tolerated)}/{len(distorted_sheets)} "
        f"({len(tolerated) / max(len(distorted_sheets), 1):.1%}) distorted images"
    )
    kept = tolerated if arguments.keep_only_tolerated else distorted_sheets
    save_distorted_sheets(kept, arguments.output_dir)
    print(
        f"Wrote {len(kept)} images and labels under {arguments.output_dir} "
        f"in {time.monotonic() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
