# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Aligned pages and classical reads of the bundled samples, as ML ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.template.alignment.template_alignment import apply_template_alignment
from src.algorithm.template.template import Template
from src.core.process_sheet import load_tuning_config
from src.processors.exceptions import SheetDetectionError
from src.utils import constants
from src.utils.image import ImageUtils
from src.utils.sheet_context import SheetContext

if TYPE_CHECKING:
    from cv2.typing import MatLike

IMAGE_FILE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
INACCURATE_SAMPLE_DIRS = (
    Path("samples/experimental/4-doc-refine/crop-curved"),
    Path("samples/experimental/1-timelines-and-dots/warp-on-points"),
)


@dataclass
class AlignedSheet:
    """A source image after classical page preprocessing, before field detection."""

    image_path: Path
    sample_dir: Path
    template_path: Path
    config_path: Path | None
    gray_image: MatLike
    colored_image: MatLike | None
    file_template: Template
    response: dict[str, str]


def collect_sample_directories(
    samples_root: Path, excluded_dirs: tuple[Path, ...] = INACCURATE_SAMPLE_DIRS
) -> list[Path]:
    excluded = {path.resolve() for path in excluded_dirs}
    return sorted(
        path.parent
        for path in samples_root.rglob(constants.TEMPLATE_FILENAME)
        if path.parent.resolve() not in excluded
    )


def get_sheet_design_key(sheet: AlignedSheet) -> str:
    """Samples reuse sheet designs under other names; equal template sizes mark one design."""
    width, height = sheet.file_template.template_dimensions
    return f"{width}x{height}"


def split_sheets_by_design(
    sheets: list[AlignedSheet], holdout_fraction: float, seed: int
) -> tuple[list[AlignedSheet], list[AlignedSheet]]:
    """Holds out whole sheet designs (seeded order) until holdout_fraction of sheets."""
    design_keys = sorted({get_sheet_design_key(sheet) for sheet in sheets})
    np.random.default_rng(seed).shuffle(design_keys)
    holdout_keys: set[str] = set()
    holdout_count = 0
    for design_key in design_keys:
        if holdout_count >= holdout_fraction * len(sheets):
            break
        holdout_keys.add(design_key)
        holdout_count += sum(
            get_sheet_design_key(sheet) == design_key for sheet in sheets
        )
    training = [s for s in sheets if get_sheet_design_key(s) not in holdout_keys]
    holdout = [s for s in sheets if get_sheet_design_key(s) in holdout_keys]
    return training, holdout


def find_nearest_config(image_dir: Path, sample_dir: Path) -> Path | None:
    for directory in [image_dir, *image_dir.parents]:
        config_path = directory / constants.CONFIG_FILENAME
        if config_path.is_file():
            return config_path
        if directory == sample_dir:
            break
    return None


def collect_sheet_images(sample_dir: Path) -> list[Path]:
    """Images the CLI would read for this template, minus nested-template trees."""
    nested_template_dirs = [
        path.parent
        for path in sample_dir.rglob(constants.TEMPLATE_FILENAME)
        if path.parent != sample_dir
    ]
    return sorted(
        path
        for path in sample_dir.rglob("*")
        if path.suffix.lower() in IMAGE_FILE_SUFFIXES
        and not any(path.is_relative_to(nested) for nested in nested_template_dirs)
    )


def load_quiet_template(template_path: Path, config_path: Path | None) -> Template:
    tuning_config = load_tuning_config(config_path, "default")
    tuning_config.outputs.show_image_level = 0
    return Template(template_path, tuning_config)


def collect_excluded_files(template: Template, image_dir: Path) -> set[Path]:
    excluded = {Path(path).resolve() for path in template.get_exclude_files()}
    evaluation_path = image_dir / constants.EVALUATION_FILENAME
    if evaluation_path.is_file():
        evaluation_config = EvaluationConfig(
            image_dir, evaluation_path, template, template.tuning_config
        )
        excluded.update(
            Path(path).resolve() for path in evaluation_config.get_exclude_files()
        )
    return excluded


def shift_scan_boxes_by_homography(
    template: Template, drift_homography: np.ndarray, image_shape: tuple[int, ...]
) -> None:
    """Nudges each scan box by the drift at its center; drift_homography is in image pixels."""
    height, width = image_shape[:2]
    template_width, template_height = template.template_dimensions
    to_template = np.diag([template_width / width, template_height / height, 1.0])
    template_homography = to_template @ drift_homography @ np.linalg.inv(to_template)
    for field in template.all_fields:
        for scan_box in field.scan_boxes:
            box_x, box_y = scan_box.get_shifted_position()
            box_width, box_height = scan_box.dimensions
            center = np.array(
                [[[box_x + box_width / 2, box_y + box_height / 2]]], dtype=np.float64
            )
            moved_x, moved_y = cv2.perspectiveTransform(center, template_homography)[
                0, 0
            ]
            scan_box.shifts = [
                scan_box.shifts[0] + round(moved_x - center[0, 0, 0]),
                scan_box.shifts[1] + round(moved_y - center[0, 0, 1]),
            ]


def read_sheet_response(
    sheet: AlignedSheet,
    gray_image: MatLike,
    colored_image: MatLike | None,
    drift_homography: np.ndarray | None = None,
) -> dict[str, str]:
    """Classical field detection (plus template alignment if configured) on an aligned page.

    drift_homography, if given, nudges bubble scan boxes instead of resampling the image.
    """
    base_template = sheet.file_template
    sheet_context = SheetContext.create_for_file(
        sheet.image_path, base_template.tuning_config
    )
    template = base_template.get_copy_for_file(
        base_template.template_layout.get_copy_for_shifting(), sheet_context
    )
    aligned_shape = gray_image.shape
    if "gray_alignment_image" in template.alignment:
        gray_image, colored_image, template = apply_template_alignment(
            gray_image, colored_image, template, template.tuning_config
        )
    if drift_homography is not None:
        shift_scan_boxes_by_homography(template, drift_homography, aligned_shape)
    response, _raw_response = template.read_omr_response(
        gray_image, colored_image, sheet.image_path
    )
    return dict(response)


def load_aligned_sheets(sample_dir: Path) -> list[AlignedSheet]:
    """Returns sheets whose classical preprocessing succeeds; undetected pages are skipped."""
    template_path = sample_dir / constants.TEMPLATE_FILENAME
    templates: dict[Path | None, Template] = {}
    excluded_by_dir: dict[Path, set[Path]] = {}
    sheets: list[AlignedSheet] = []
    for image_path in collect_sheet_images(sample_dir):
        config_path = find_nearest_config(image_path.parent, sample_dir)
        if config_path not in templates:
            templates[config_path] = load_quiet_template(template_path, config_path)
        template = templates[config_path]
        if image_path.parent not in excluded_by_dir:
            excluded_by_dir[image_path.parent] = collect_excluded_files(
                template, image_path.parent
            )
        if image_path.resolve() in excluded_by_dir[image_path.parent]:
            continue
        sheet_context = SheetContext.create_for_file(image_path, template.tuning_config)
        gray_image, colored_image, file_template = read_and_preprocess_sheet_only(
            sheet_context, template
        )
        if gray_image is None:
            continue
        sheet = AlignedSheet(
            image_path=image_path,
            sample_dir=sample_dir,
            template_path=template_path,
            config_path=config_path,
            gray_image=gray_image,
            colored_image=colored_image,
            file_template=file_template,
            response={},
        )
        sheet.response = read_sheet_response(sheet, gray_image, colored_image)
        sheets.append(sheet)
    return sheets


def read_and_preprocess_sheet_only(
    sheet_context: SheetContext, template: Template
) -> tuple[MatLike | None, MatLike | None, Template]:
    """Page preprocessing without template alignment, which read_sheet_response reruns."""
    gray_image, colored_image = ImageUtils.read_image_util(
        sheet_context.file_path, template.tuning_config
    )
    try:
        return template.apply_preprocessors(sheet_context, gray_image, colored_image)
    except SheetDetectionError:
        return None, None, template


def draw_scan_box_mask(template: Template, image_shape: tuple[int, int]) -> MatLike:
    """Filled scan boxes of the (preprocessing-shifted) layout, resized to image_shape."""
    template_width, template_height = template.template_dimensions
    mask = np.zeros((template_height, template_width), dtype=np.uint8)
    for field in template.all_fields:
        for scan_box in field.scan_boxes:
            box_x, box_y = scan_box.get_shifted_position()
            box_width, box_height = scan_box.dimensions
            cv2.rectangle(
                mask,
                (int(box_x), int(box_y)),
                (int(box_x + box_width), int(box_y + box_height)),
                255,
                thickness=-1,
            )
    height, width = image_shape
    return ImageUtils.resize_single(mask, width, height)
