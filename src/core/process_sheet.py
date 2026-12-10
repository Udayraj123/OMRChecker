# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.algorithm.template.alignment.template_alignment import apply_template_alignment
from src.algorithm.template.template import Template
from src.core.processed_sheet import ProcessedSheet
from src.core.sheet_diagnosis import (
    SheetDiagnosis,
    build_detection_diagnosis,
    build_image_read_diagnosis,
)
from src.core.sheet_result import SheetResult
from src.processors.exceptions import SheetDetectionError
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils import constants
from src.utils.exceptions import InputConfigurationError
from src.utils.file import PathUtils
from src.utils.image import ImageReadError, ImageUtils
from src.utils.logger import logger
from src.utils.parsing import open_config_with_defaults
from src.utils.sheet_context import SheetContext

if TYPE_CHECKING:
    from cv2.typing import MatLike
    from dotmap import DotMap

    from src.algorithm.evaluation.evaluation_config_for_set import (
        EvaluationConfigForSet,
    )


def require_existing_file(path: Path | str, description: str) -> Path:
    resolved_path = Path(path)
    if not resolved_path.is_file():
        msg = f"{description} not found: {resolved_path}"
        raise FileNotFoundError(msg)
    return resolved_path


def load_tuning_config(config_json: Path | str | None, output_mode: str) -> DotMap:
    if config_json is None:
        return CONFIG_DEFAULTS
    return open_config_with_defaults(
        require_existing_file(config_json, "config.json"),
        {"outputMode": output_mode, "debug": False},
    )


def process_sheet(  # noqa: PLR0913
    *,
    image: Path | str,
    template_json: Path | str,
    config_json: Path | str | None = None,
    evaluation_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    output_mode: str = "default",
    timeout_seconds: float | None = None,
) -> SheetResult:
    """Process one sheet image into a typed SheetResult (CLI/HTTP shared seam)."""
    return open_processed_sheet(
        image=image,
        template_json=template_json,
        config_json=config_json,
        evaluation_json=evaluation_json,
        output_dir=output_dir,
        output_mode=output_mode,
        timeout_seconds=timeout_seconds,
    ).result


def open_processed_sheet(  # noqa: PLR0913
    *,
    image: Path | str,
    template_json: Path | str,
    config_json: Path | str | None = None,
    evaluation_json: Path | str | None = None,
    output_dir: Path | str | None = None,
    output_mode: str = "default",
    timeout_seconds: float | None = None,
) -> ProcessedSheet:
    """process_sheet, keeping the in-memory images used to draw the checked sheet."""
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    image_path = require_existing_file(image, "image")
    template_path = require_existing_file(template_json, "template.json")

    tuning_config = load_tuning_config(config_json, output_mode)
    template = Template(template_path, tuning_config)

    resolved_output = Path(output_dir) if output_dir is not None else Path("outputs")
    template.reset_and_setup_for_directory(resolved_output)

    evaluation_config = None
    if evaluation_json is not None:
        evaluation_path = require_existing_file(evaluation_json, "evaluation.json")
        evaluation_config = EvaluationConfig(
            evaluation_path.parent,
            evaluation_path,
            template,
            tuning_config,
        )

    sheet_paths = ImageUtils.prepare_sheet_images(
        image_path,
        tuning_config,
        template.directory_handler.path_utils.pdf_pages_dir,
    )
    if len(sheet_paths) != 1:
        msg = (
            f"process_sheet expects a single page; PDF '{image_path.name}' "
            f"resolved to {len(sheet_paths)} pages. Set pdf_params.pdf_page "
            "to one page, or use the directory CLI for multi-page PDFs."
        )
        raise InputConfigurationError(msg)

    return process_sheet_with_template(
        file_path=sheet_paths[0],
        template=template,
        evaluation_config=evaluation_config,
        output_mode=output_mode,
        deadline=deadline,
    )


def read_and_preprocess_sheet(
    sheet_context: SheetContext, template: Template, files_counter: int | None
) -> tuple[MatLike | None, MatLike | None, Template, SheetDiagnosis | None]:
    """Read and preprocess one sheet, retaining an actionable failure diagnosis."""
    file_path = sheet_context.file_path
    tuning_config = template.tuning_config
    try:
        gray_image, colored_image = ImageUtils.read_image_util(file_path, tuning_config)
    except ImageReadError as error:
        logger.error(f"Unable to read sheet image '{file_path}': {error}")
        return None, None, template, build_image_read_diagnosis(error)

    counter_prefix = f"({files_counter}) " if files_counter is not None else ""
    logger.info(
        f"{counter_prefix}Opening image: \t'{file_path}'\tResolution: {gray_image.shape}"
    )
    sheet_context.debug_images.append_save_image(
        "Input Image", range(1, 7), gray_image, colored_image
    )

    try:
        gray_image, colored_image, template = template.apply_preprocessors(
            sheet_context, gray_image, colored_image
        )
    except SheetDetectionError as error:
        logger.error(f"Sheet not detected in '{file_path}': {error}")
        return None, None, template, build_detection_diagnosis(error)

    if "gray_alignment_image" in template.alignment:
        sheet_context.validate_deadline("template alignment")
        gray_image, colored_image, template = apply_template_alignment(
            gray_image, colored_image, template, tuning_config
        )
    return gray_image, colored_image, template, None


def build_undetected_sheet(
    file_id: str, template: Template, diagnosis: SheetDiagnosis
) -> ProcessedSheet:
    result = SheetResult(
        file_id=file_id,
        response={},
        raw_response={},
        error_code=constants.ERROR_CODES.NO_MARKER_ERR,
        diagnosis=diagnosis,
    )
    return ProcessedSheet(
        result=result,
        template=template,
        gray_image=None,
        colored_image=None,
        field_id_to_interpretation={},
        evaluation_config_for_response=None,
    )


def evaluate_sheet_response(
    evaluation_config: EvaluationConfig | None,
    concatenated_omr_response: dict[str, str],
    file_path: Path,
) -> tuple[float | None, dict[str, Any] | None, EvaluationConfigForSet | None]:
    """Returns (score, evaluation_meta, evaluation_config_for_response), all None if unmatched."""
    if evaluation_config is None:
        return None, None, None
    evaluation_config_for_response = (
        evaluation_config.get_evaluation_config_for_response(
            concatenated_omr_response, file_path
        )
    )
    if evaluation_config_for_response is None:
        return None, None, None
    score, evaluation_meta = evaluate_concatenated_response(
        concatenated_omr_response, evaluation_config_for_response
    )
    return score, evaluation_meta, evaluation_config_for_response


def process_sheet_with_template(  # noqa: PLR0913
    *,
    file_path: Path,
    template: Template,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
    files_counter: int | None = None,
    deadline: float | None = None,
) -> ProcessedSheet:
    """Per-file session over an already-built template (immutable geometry reuse).

    deadline is a time.monotonic() value; SheetTimeoutError is raised once it passes.
    """
    file_id = str(PathUtils.remove_non_utf_characters(file_path.name))
    sheet_context = SheetContext.create_for_file(
        file_path, template.tuning_config, deadline
    )
    gray_image, colored_image, template, diagnosis = read_and_preprocess_sheet(
        sheet_context, template, files_counter
    )
    if gray_image is None:
        if diagnosis is None:
            msg = "Undetected sheet must include a diagnosis"
            raise RuntimeError(msg)
        return build_undetected_sheet(file_id, template, diagnosis)

    sheet_context.validate_deadline("detection")
    concatenated_omr_response, raw_omr_response = template.read_omr_response(
        gray_image, colored_image, file_path
    )
    (
        is_multi_marked,
        is_identifier_multi_marked,
        field_id_to_interpretation,
    ) = template.get_omr_metrics_for_file(str(file_path))
    score, evaluation_meta, evaluation_config_for_response = evaluate_sheet_response(
        evaluation_config, concatenated_omr_response, file_path
    )
    output_omr_response = (
        raw_omr_response
        if output_mode == constants.OUTPUT_MODES.MODERATION
        else concatenated_omr_response
    )
    artifact_paths = {"marked_dir": str(template.get_save_marked_dir())}

    result = SheetResult(
        file_id=file_id,
        response=dict(output_omr_response),
        raw_response=dict(raw_omr_response),
        score=score,
        is_multi_marked=bool(is_multi_marked),
        is_identifier_multi_marked=bool(is_identifier_multi_marked),
        error_code=None,
        artifact_paths=artifact_paths,
        evaluation_meta=evaluation_meta,
    )
    return ProcessedSheet(
        result=result,
        template=template,
        gray_image=gray_image,
        colored_image=colored_image,
        field_id_to_interpretation=field_id_to_interpretation,
        evaluation_config_for_response=evaluation_config_for_response,
    )
