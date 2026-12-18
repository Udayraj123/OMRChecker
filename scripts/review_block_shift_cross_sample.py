# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

r"""Cross-sample block-shift review: one photo as referenceImage, rest as probes.

Builds an isolated workdir under outputs/ (gitignored), trains the hard curriculum,
runs null / SIFT / ML on each probe, and writes CSVs + a REVIEW.md for humans.

Examples:
    uv run python scripts/review_block_shift_cross_sample.py \
        --label sandeep-neet \
        --sample-dir samples/community/Sandeep-1507 \
        --template samples/community/Sandeep-1507/template.json \
        --images samples/community/Sandeep-1507/NEET-2021/omr-1.png \
                 samples/community/Sandeep-1507/NEET-2021/omr-2.png \
                 samples/community/Sandeep-1507/NEET-2021/omr-3.png \
        --reference-index 0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from dotmap import DotMap

from src.algorithm.template.alignment.block_shift_estimator import (
    MlBlockShiftEstimator,
    NullBlockShiftEstimator,
    SiftBlockShiftEstimator,
    apply_template_alignment_with_estimator,
    clear_block_shift_model_cache,
    load_cached_block_shift_model,
)
from src.algorithm.template.layout.template_drawing import TemplateDrawing
from src.algorithm.template.template import Template
from src.core.process_sheet import process_sheet
from src.ml.block_shift_constants import (
    BLOCK_SHIFT_ARCHITECTURE_NAME,
    DEFAULT_BUBBLE_SIZE_PX,
    DEFAULT_INPUT_SIZE,
    DEFAULT_MAX_SHIFT_PX,
    DEFAULT_SIFT_VETO_MAX_AGREE_PX,
    LOSS_CURVE_SHOW_IMAGE_LEVEL,
)
from src.ml.block_shift_model import (
    BlockShiftTrainingSettings,
    maybe_save_block_shift_loss_curve,
    save_block_shift_weights,
    train_block_shift_model,
)
from src.ml.block_shift_training import (
    BlockShiftTemplateLayout,
    iter_block_shift_training_pairs,
    resolve_holdout_probe_index,
    sample_block_shift_curriculum,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.constants import CLR_DARK_BLUE, CLR_DARK_GREEN
from src.utils.drawing import DrawingUtils
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.sheet_context import SheetContext

# Review runs longer than the library training defaults on purpose.
_REVIEW_TRAIN_STEPS = 500
_REVIEW_BATCH_SIZE = 32
_REVIEW_TRAIN_SHIFT_COUNT = 40
_CHECKPOINT_NAME = "block_shift.pt"
_EVAL_PAIR_CAP = 64
_EVAL_PAIR_FLOOR = 8
_EVAL_PAIR_FRACTION = 10


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip().splitlines()[0]
    )
    parser.add_argument("--label", required=True, help="Review folder name")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--reference-index",
        type=int,
        default=0,
        help="Which --images entry becomes alignment.referenceImage",
    )
    parser.add_argument(
        "--reference-file",
        type=Path,
        help="Optional external reference image (overrides --reference-index)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/ml/block_shift_review"),
    )
    parser.add_argument("--steps", type=int, default=_REVIEW_TRAIN_STEPS)
    parser.add_argument("--batch-size", type=int, default=_REVIEW_BATCH_SIZE)
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument(
        "--train-shift-count", type=int, default=_REVIEW_TRAIN_SHIFT_COUNT
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-displacement",
        type=int,
        default=None,
        help="Defaults to ~1.0 x median bubble size",
    )
    parser.add_argument(
        "--strip-preprocessors",
        action="store_true",
        help="Drop template preProcessors (useful to isolate block-shift)",
    )
    parser.add_argument(
        "--show-image-level",
        type=int,
        default=0,
        help=(
            f"When > {LOSS_CURVE_SHOW_IMAGE_LEVEL}, save the training loss curve "
            "under the review workdir"
        ),
    )
    parser.add_argument(
        "--holdout-index",
        type=int,
        default=None,
        help="Probe index excluded from training (default: last when 2+ probes)",
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Train on every probe (disables default last-probe holdout)",
    )
    parser.add_argument(
        "--no-reference-page",
        action="store_true",
        help="Do not add synthetic pairs from reference.png as the page",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="NCC gate written into process_sheet ML config",
    )
    parser.add_argument(
        "--sift-veto",
        action="store_true",
        help="Enable SIFT/ML disagreement veto in process_sheet ML config",
    )
    parser.add_argument(
        "--sift-veto-max-agree-px",
        type=int,
        default=DEFAULT_SIFT_VETO_MAX_AGREE_PX,
        help="Manhattan agreement threshold for --sift-veto",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Use this checkpoint instead of training (copied into the workdir)",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Ignore an existing workdir block_shift.pt and retrain",
    )
    return parser.parse_args()


def _prepare_workdir(
    arguments: argparse.Namespace,
) -> tuple[Path, Path, list[Path], Path]:
    work = arguments.output_root / arguments.label
    preserved_checkpoint: bytes | None = None
    checkpoint_path = work / _CHECKPOINT_NAME
    if (
        work.exists()
        and checkpoint_path.is_file()
        and not arguments.force_train
        and arguments.weights is None
    ):
        preserved_checkpoint = checkpoint_path.read_bytes()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    if preserved_checkpoint is not None:
        checkpoint_path.write_bytes(preserved_checkpoint)
    template_data = json.loads(arguments.template.read_text(encoding="utf-8"))
    if arguments.strip_preprocessors:
        template_data["preProcessors"] = []

    # Keep template.json next to images: referenceImage is resolved from template parent.
    image_paths = [path.resolve() for path in arguments.images]
    for path in image_paths:
        if not path.is_file():
            msg = f"missing image: {path}"
            raise FileNotFoundError(msg)
        shutil.copy2(path, work / path.name)

    if arguments.reference_file is not None:
        ref_src = arguments.reference_file.resolve()
        ref_name = ref_src.name
        if not (work / ref_name).is_file():
            shutil.copy2(ref_src, work / ref_name)
    else:
        ref_src = image_paths[arguments.reference_index]
        ref_name = ref_src.name

    bubble = template_data.get("bubbleDimensions") or [
        DEFAULT_BUBBLE_SIZE_PX,
        DEFAULT_BUBBLE_SIZE_PX,
    ]
    bubble_size = round((float(bubble[0]) + float(bubble[1])) / 2)
    max_displacement = (
        arguments.max_displacement
        if arguments.max_displacement is not None
        else max(8, bubble_size)
    )
    # Margins ~ half a block; keep positive integers.
    margin = max(20, bubble_size * 3)
    template_data["alignment"] = {
        "referenceImage": ref_name,
        "margins": {
            "top": margin,
            "bottom": margin,
            "left": margin,
            "right": margin,
        },
        "maxDisplacement": max_displacement,
    }
    template_path = work / "template.json"
    template_path.write_text(json.dumps(template_data, indent=2), encoding="utf-8")

    # Minimal config with quiet outputs.
    config = {
        "outputs": {
            "show_image_level": 0,
            "save_image_level": 0,
            "share_gif": {"enabled": False},
            "watermark": {"enabled": False},
        }
    }
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    if arguments.reference_file is None:
        probe_paths = [
            work / path.name for path in image_paths if path.name != ref_name
        ]
    else:
        probe_paths = [work / path.name for path in image_paths]

    return work, template_path, probe_paths, work / ref_name


def _load_resized_page_and_layout(
    template_path: Path, page_path: Path, tuning: DotMap
) -> tuple[BlockShiftTemplateLayout, Any, Any, int]:
    template = Template(template_path, tuning)
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, tuning)
    page_gray, _colored, file_template = template.apply_preprocessors(
        SheetContext.create_for_file(page_path, tuning), raw_gray, raw_colored
    )
    reference = file_template.alignment.get("gray_alignment_image")
    if reference is None:
        msg = "template alignment.referenceImage failed to load"
        raise ValueError(msg)
    page_resized, reference_resized = ImageUtils.resize_to_dimensions(
        file_template.template_dimensions, page_gray, reference
    )
    max_displacement = int(file_template.alignment["maxDisplacement"])
    layout = BlockShiftTemplateLayout(
        margins=file_template.alignment["margins"],
        max_displacement=max_displacement,
        field_blocks=file_template.field_blocks,
    )
    return layout, page_resized, reference_resized, max_displacement


def _append_curriculum_pairs(  # noqa: PLR0913
    *,
    train_pairs: list,
    page_gray,
    reference_gray,
    layout: BlockShiftTemplateLayout,
    shifts: list[tuple[int, int]],
    rng: np.random.Generator,
) -> None:
    photo = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
    for shift in shifts:
        train_pairs.extend(
            iter_block_shift_training_pairs(
                page_gray=page_gray,
                reference_gray=reference_gray,
                layout=layout,
                shift_xy=shift,
                photometric_rng=photo,
            )
        )


def _train_weights(
    *,
    work: Path,
    template_path: Path,
    probe_paths: list[Path],
    arguments: argparse.Namespace,
) -> tuple[Path, dict[str, Any]]:
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    train_pairs = []
    layout = None
    max_displacement = int(DEFAULT_MAX_SHIFT_PX)
    bubble_size = DEFAULT_BUBBLE_SIZE_PX
    rng = np.random.default_rng(arguments.seed)
    holdout_index = (
        None
        if arguments.no_holdout
        else resolve_holdout_probe_index(
            len(probe_paths), requested=arguments.holdout_index
        )
    )
    train_page_names: list[str] = []
    holdout_name = None if holdout_index is None else probe_paths[holdout_index].name
    reference_page_pairs = 0
    for index, page_path in enumerate(probe_paths):
        layout, page_gray, reference_gray, max_displacement = (
            _load_resized_page_and_layout(template_path, page_path, tuning)
        )
        dims = [
            float(getattr(block, "bubble_dimensions", [bubble_size, bubble_size])[0])
            for block in layout.field_blocks
        ]
        if dims:
            bubble_size = round(float(np.median(dims)))
        if index == holdout_index:
            continue
        train_page_names.append(page_path.name)
        shifts = sample_block_shift_curriculum(
            max_displacement=max_displacement,
            bubble_size_px=bubble_size,
            count=arguments.train_shift_count,
            rng=rng,
        )
        _append_curriculum_pairs(
            train_pairs=train_pairs,
            page_gray=page_gray,
            reference_gray=reference_gray,
            layout=layout,
            shifts=shifts,
            rng=rng,
        )
        if not arguments.no_reference_page:
            before = len(train_pairs)
            _append_curriculum_pairs(
                train_pairs=train_pairs,
                page_gray=reference_gray,
                reference_gray=reference_gray,
                layout=layout,
                shifts=shifts,
                rng=rng,
            )
            reference_page_pairs += len(train_pairs) - before
    if not train_pairs:
        msg = "no training pairs after holdout; pass --no-holdout or more probes"
        raise ValueError(msg)
    settings = BlockShiftTrainingSettings(
        steps=arguments.steps,
        batch_size=arguments.batch_size,
        input_size=arguments.input_size,
        max_shift_px=float(max_displacement),
        seed=arguments.seed,
    )
    eval_count = min(
        _EVAL_PAIR_CAP,
        max(_EVAL_PAIR_FLOOR, len(train_pairs) // _EVAL_PAIR_FRACTION),
    )
    eval_pairs = train_pairs[:eval_count]
    model, history = train_block_shift_model(
        train_pairs, settings, eval_pairs=eval_pairs
    )
    weights = work / _CHECKPOINT_NAME
    loss_curve = maybe_save_block_shift_loss_curve(
        history.losses,
        work / "loss_curve.png",
        show_image_level=arguments.show_image_level,
        smoothed_losses=history.smoothed_losses,
        eval_steps=history.eval_steps,
        eval_losses=history.eval_losses,
    )
    metadata = {
        "input_size": settings.input_size,
        "max_shift_px": settings.max_shift_px,
        "steps": settings.steps,
        "train_pairs": len(train_pairs),
        "final_loss": history.losses[-1] if history.losses else None,
        "architecture": BLOCK_SHIFT_ARCHITECTURE_NAME,
        "bubble_size_px": bubble_size,
        "loss_curve": None if loss_curve is None else str(loss_curve),
        "train_pages": train_page_names,
        "holdout_page": holdout_name,
        "reference_page_pairs": reference_page_pairs,
    }
    save_block_shift_weights(model, weights, metadata)
    return weights, metadata


def _resolve_or_train_weights(
    *,
    work: Path,
    template_path: Path,
    probe_paths: list[Path],
    arguments: argparse.Namespace,
) -> tuple[Path, dict[str, Any]]:
    """Reuse workdir/--weights checkpoint when present; otherwise train."""
    destination = work / _CHECKPOINT_NAME
    if arguments.weights is not None:
        source = arguments.weights.resolve()
        if not source.is_file():
            msg = f"--weights not found: {source}"
            raise FileNotFoundError(msg)
        if source != destination.resolve():
            shutil.copy2(source, destination)
        clear_block_shift_model_cache()
        _model, metadata = load_cached_block_shift_model(destination)
        print(f"Using --weights {source} -> {destination}")
        return destination, metadata
    if destination.is_file() and not arguments.force_train:
        clear_block_shift_model_cache()
        _model, metadata = load_cached_block_shift_model(destination)
        print(f"Reusing checkpoint {destination} (pass --force-train to retrain)")
        return destination, metadata
    return _train_weights(
        work=work,
        template_path=template_path,
        probe_paths=probe_paths,
        arguments=arguments,
    )


def _block_shifts(file_template: Template) -> dict[str, list[int]]:
    shifts: dict[str, list[int]] = {}
    for field_block in file_template.field_blocks:
        if field_block.fields and field_block.fields[0].scan_boxes:
            box = field_block.fields[0].scan_boxes[0]
            shifts[field_block.name] = [int(box.shifts[0]), int(box.shifts[1])]
    return shifts


def _promote_scan_box_shifts_onto_field_blocks(file_template: Template) -> None:
    """Move scan-box shifts onto field_block so layout drawing labels/boxes match.

    Detection stores the nudge on each scan box and leaves ``field_block.shifts`` at
    zero. ``TemplateDrawing.draw_only_field_blocks`` labels/boxes use the block shift
    and also add scan-box shifts, so promote then clear scan boxes for drawing only.
    """
    for field_block in file_template.field_blocks:
        if not field_block.fields or not field_block.fields[0].scan_boxes:
            continue
        box = field_block.fields[0].scan_boxes[0]
        field_block.shifts = [int(box.shifts[0]), int(box.shifts[1])]
        for field in field_block.fields:
            for scan_box in field.scan_boxes:
                scan_box.shifts = [0, 0]


def _draw_field_blocks_layout(
    page_gray: np.ndarray,
    file_template: Template,
    *,
    label: str,
    color: tuple[int, int, int],
) -> np.ndarray:
    page_bgr = (
        cv2.cvtColor(page_gray, cv2.COLOR_GRAY2BGR)
        if page_gray.ndim == 2
        else page_gray.copy()
    )
    _promote_scan_box_shifts_onto_field_blocks(file_template)
    drawn = TemplateDrawing(file_template).draw_only_field_blocks(
        page_bgr, shifted=True, should_copy=False, thickness=2, border=2
    )
    DrawingUtils.draw_text(
        drawn,
        label,
        [16, 36],
        text_size=1.0,
        thickness=2,
        color=color,
    )
    return drawn


def _write_null_vs_ml_layout_stack(  # noqa: PLR0913
    *,
    out_dir: Path,
    layouts_dir: Path,
    page_name: str,
    page_gray: np.ndarray,
    null_template: Template | None,
    ml_template: Template | None,
) -> Path | None:
    if null_template is None or ml_template is None:
        return None
    left = _draw_field_blocks_layout(
        page_gray,
        null_template,
        label="null (no shift)",
        color=CLR_DARK_BLUE,
    )
    right = _draw_field_blocks_layout(
        page_gray,
        ml_template,
        label="ml (shifted)",
        color=CLR_DARK_GREEN,
    )
    stack = ImageUtils.get_padded_hstack([left, right])
    file_name = f"{Path(page_name).stem}_null_vs_ml_layout.jpg"
    stack_path = out_dir / file_name
    ImageUtils.save_img(str(stack_path), stack)
    # Flat copy: runs/<page.jpg>/ confuses some editors that treat the dir as an image.
    layouts_dir.mkdir(parents=True, exist_ok=True)
    flat_path = layouts_dir / file_name
    ImageUtils.save_img(str(flat_path), stack)
    return flat_path


def _run_estimator_modes(  # noqa: PLR0913
    *,
    template_path: Path,
    page_path: Path,
    weights: Path,
    metadata: dict[str, Any],
    out_dir: Path,
    layouts_dir: Path,
    work: Path,
    arguments: argparse.Namespace,
) -> dict[str, Any]:
    clear_block_shift_model_cache()
    model, loaded = load_cached_block_shift_model(weights)
    input_size = int(loaded.get("input_size", metadata["input_size"]))
    max_shift_px = float(loaded.get("max_shift_px", metadata["max_shift_px"]))
    modes = {
        "null": NullBlockShiftEstimator(),
        "sift": SiftBlockShiftEstimator(),
        "ml": MlBlockShiftEstimator(
            model,
            input_size=input_size,
            max_shift_px=max_shift_px,
            sift_veto_enabled=bool(arguments.sift_veto),
            sift_veto_max_agree_px=int(arguments.sift_veto_max_agree_px),
        ),
    }
    tuning = DotMap(deepcopy(CONFIG_DEFAULTS.toDict()), _dynamic=False)
    tuning.outputs.show_image_level = 0
    tuning.extensions.training.block_shift_corrector.minConfidence = float(
        arguments.min_confidence
    )
    tuning.extensions.training.block_shift_corrector.siftVeto.enabled = bool(
        arguments.sift_veto
    )
    tuning.extensions.training.block_shift_corrector.siftVeto.maxAgreePx = int(
        arguments.sift_veto_max_agree_px
    )
    raw_gray, raw_colored = ImageUtils.read_image_util(page_path, tuning)
    summary: dict[str, Any] = {"page": page_path.name, "modes": {}}
    page_for_draw: np.ndarray | None = None
    null_template: Template | None = None
    ml_template: Template | None = None
    for mode_name, estimator in modes.items():
        mode_dir = out_dir / mode_name
        mode_dir.mkdir(parents=True, exist_ok=True)
        try:
            template = Template(template_path, tuning)
            page_gray, colored, file_template = template.apply_preprocessors(
                SheetContext.create_for_file(page_path, tuning),
                raw_gray.copy(),
                None if raw_colored is None else raw_colored.copy(),
            )
            page_out, colored_out, file_template = (
                apply_template_alignment_with_estimator(
                    page_gray, colored, file_template, tuning, estimator=estimator
                )
            )
            response, _raw = file_template.read_omr_response(
                page_out, colored_out, page_path
            )
            shifts = _block_shifts(file_template)
            ImageUtils.save_img(str(mode_dir / page_path.name), page_out)
            (mode_dir / f"{page_path.stem}_shifts.json").write_text(
                json.dumps(shifts, indent=2), encoding="utf-8"
            )
            (mode_dir / f"{page_path.stem}_response.json").write_text(
                json.dumps(response, indent=2), encoding="utf-8"
            )
            summary["modes"][mode_name] = {
                "shifts": shifts,
                "response": response,
                "error": None,
            }
            page_for_draw = page_out
            if mode_name == "null":
                null_template = file_template
            elif mode_name == "ml":
                ml_template = file_template
        except Exception as exc:  # noqa: BLE001 - review harness must keep other modes
            logger.error("%s mode failed on %s: %s", mode_name, page_path.name, exc)
            summary["modes"][mode_name] = {
                "shifts": {},
                "response": {},
                "error": f"{type(exc).__name__}: {exc}",
            }
            (mode_dir / f"{page_path.stem}_error.txt").write_text(
                summary["modes"][mode_name]["error"], encoding="utf-8"
            )
    if page_for_draw is not None:
        stack_path = _write_null_vs_ml_layout_stack(
            out_dir=out_dir,
            layouts_dir=layouts_dir,
            page_name=page_path.name,
            page_gray=page_for_draw,
            null_template=null_template,
            ml_template=ml_template,
        )
        if stack_path is not None:
            summary["null_vs_ml_layout"] = str(stack_path.relative_to(work))
    return summary


def _answer_diffs(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    keys = sorted(set(a) | set(b))
    return [(key, a.get(key), b.get(key)) for key in keys if a.get(key) != b.get(key)]


def _answer_agreement(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float | int]:
    keys = sorted(set(a) | set(b))
    if not keys:
        return {"fields": 0, "agree": 0, "agree_rate": 1.0}
    agree = sum(1 for key in keys if a.get(key) == b.get(key))
    return {
        "fields": len(keys),
        "agree": agree,
        "agree_rate": agree / len(keys),
    }


def _write_review_md(  # noqa: C901, PLR0912
    work: Path,
    *,
    arguments: argparse.Namespace,
    metadata: dict[str, Any],
    page_summaries: list[dict[str, Any]],
    ref_name: str,
) -> None:
    lines = [
        f"# Block-shift review: `{arguments.label}`",
        "",
        f"- Sample dir: `{arguments.sample_dir}`",
        f"- Template: `{arguments.template}`",
        f"- Reference image: `{ref_name}`",
        f"- Probes: {', '.join(item['page'] for item in page_summaries)}",
        (
            f"- Train: steps={arguments.steps}, "
            f"pairs~{metadata.get('train_pairs')}, "
            f"final_loss={metadata.get('final_loss')}"
        ),
        (
            f"- max_shift_px={metadata.get('max_shift_px')}, "
            f"bubble~{metadata.get('bubble_size_px')}"
        ),
    ]
    if metadata.get("loss_curve"):
        lines.append(f"- Loss curve: `{Path(metadata['loss_curve']).name}`")
    if metadata.get("train_pages") is not None:
        lines.append(f"- Train pages: {', '.join(metadata['train_pages']) or '(none)'}")
    if metadata.get("holdout_page"):
        lines.append(f"- Holdout page (not in train): `{metadata['holdout_page']}`")
    if metadata.get("reference_page_pairs"):
        lines.append(f"- Reference-as-page pairs: {metadata['reference_page_pairs']}")
    lines.extend(
        [
            "",
            "Modes: **null** (no box nudge), **sift** (classical), **ml** (trained).",
            "SIFT is shown for context only - do not treat it as ground truth.",
            "",
        ]
    )
    for item in page_summaries:
        holdout_tag = (
            " *(holdout)*" if item["page"] == metadata.get("holdout_page") else ""
        )
        lines.append(f"## {item['page']}{holdout_tag}")
        null_mode = item["modes"].get("null", {})
        sift_mode = item["modes"].get("sift", {})
        ml_mode = item["modes"].get("ml", {})
        for mode_name, mode in (
            ("null", null_mode),
            ("sift", sift_mode),
            ("ml", ml_mode),
        ):
            if mode.get("error"):
                lines.append(f"- `{mode_name}` **failed**: `{mode['error']}`")
        null_r = null_mode.get("response") or {}
        sift_r = sift_mode.get("response") or {}
        ml_r = ml_mode.get("response") or {}
        agreement = _answer_agreement(null_r, ml_r)
        lines.append(
            f"- null↔ml agree: **{agreement['agree']}/{agreement['fields']}** "
            f"({agreement['agree_rate']:.1%})"
        )
        if not sift_mode.get("error"):
            lines.append(
                f"- Answer diffs null→sift: **{len(_answer_diffs(null_r, sift_r))}**"
            )
        lines.append(f"- Answer diffs null→ml: **{len(_answer_diffs(null_r, ml_r))}**")
        if not sift_mode.get("error"):
            lines.append(
                f"- Answer diffs sift→ml: **{len(_answer_diffs(sift_r, ml_r))}**"
            )
        ml_shifts = ml_mode.get("shifts") or {}
        nonzero = sum(1 for shift in ml_shifts.values() if shift != [0, 0])
        lines.append(f"- ML nonzero blocks: {nonzero}/{len(ml_shifts)}")
        lines.append("")
        lines.append("Sample ML shifts:")
        for name, shift in list(ml_shifts.items())[:12]:
            lines.append(f"  - `{name}`: {shift}")
        lines.append("")
        diffs = _answer_diffs(null_r, ml_r)[:20]
        if diffs:
            lines.append("null vs ml answer changes:")
            for key, left, right in diffs:
                lines.append(f"  - `{key}`: {left!r} → {right!r}")
            lines.append("")
        layout = item.get("null_vs_ml_layout")
        if layout:
            lines.append(f"- Layout compare (null | ml): `{layout}`")
        lines.append(
            f"Checked crops: `runs/{item['page']}/null|sift|ml/{item['page']}`"
        )
        lines.append("")
    lines.append("## How to review")
    lines.append(
        "1. Open `*_null_vs_ml_layout.jpg` (field blocks drawn; left=null, right=ml)."
    )
    lines.append("2. Prefer ML vs null: did bubble boxes land on marks better?")
    lines.append("3. Ignore SIFT unless it clearly helps on a block.")
    (work / "REVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    arguments = parse_arguments()
    logger.set_log_levels(
        {"debug": False, "info": False, "warning": False, "error": True}
    )
    work, template_path, probe_paths, ref_path = _prepare_workdir(arguments)
    print(f"Workdir: {work}")
    print(f"Reference: {ref_path.name}")
    print(f"Probes: {[path.name for path in probe_paths]}")
    weights, metadata = _resolve_or_train_weights(
        work=work,
        template_path=template_path,
        probe_paths=probe_paths,
        arguments=arguments,
    )
    print(f"Checkpoint {weights} ({metadata})")

    layouts_dir = work / "layouts"
    page_summaries = []
    for page_path in probe_paths:
        page_out = work / "runs" / page_path.name
        summary = _run_estimator_modes(
            template_path=template_path,
            page_path=page_path,
            weights=weights,
            metadata=metadata,
            out_dir=page_out,
            layouts_dir=layouts_dir,
            work=work,
            arguments=arguments,
        )
        page_summaries.append(summary)
        # End-to-end process_sheet with ML on for a Results CSV the reviewer can open.
        block_shift_cfg: dict[str, Any] = {
            "enabled": True,
            "weights": str(weights.resolve()),
            "input_size": int(metadata["input_size"]),
            "minConfidence": float(arguments.min_confidence),
            "siftVeto": {
                "enabled": bool(arguments.sift_veto),
                "maxAgreePx": int(arguments.sift_veto_max_agree_px),
            },
        }
        ml_config = {
            "outputs": {
                "show_image_level": 0,
                "save_image_level": 1,
                "share_gif": {"enabled": False},
                "watermark": {"enabled": False},
            },
            "extensions": {"training": {"block_shift_corrector": block_shift_cfg}},
        }
        ml_config_path = work / f"config_ml_{page_path.stem}.json"
        ml_config_path.write_text(json.dumps(ml_config, indent=2), encoding="utf-8")
        process_sheet(
            image=page_path,
            template_json=template_path,
            config_json=ml_config_path,
            output_dir=work / "process_sheet_ml" / page_path.stem,
        )

    # Flat CSV of answer diffs for spreadsheet review.
    csv_path = work / "answer_diff_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "page",
                "field",
                "null",
                "sift",
                "ml",
                "null_vs_ml",
                "sift_vs_ml",
            ]
        )
        for item in page_summaries:
            null_r = item["modes"]["null"]["response"]
            sift_r = item["modes"]["sift"]["response"]
            ml_r = item["modes"]["ml"]["response"]
            keys = sorted(set(null_r) | set(sift_r) | set(ml_r))
            for key in keys:
                n, s, m = null_r.get(key), sift_r.get(key), ml_r.get(key)
                if n == s == m:
                    continue
                writer.writerow([item["page"], key, n, s, m, int(n != m), int(s != m)])

    _write_review_md(
        work,
        arguments=arguments,
        metadata=metadata,
        page_summaries=page_summaries,
        ref_name=ref_path.name,
    )
    (work / "summary.json").write_text(
        json.dumps({"metadata": metadata, "pages": page_summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {work / 'REVIEW.md'} and {csv_path}")


if __name__ == "__main__":
    main()
