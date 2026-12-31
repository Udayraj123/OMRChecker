# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.evaluation.evaluation_meta import evaluate_concatenated_response
from src.algorithm.template.alignment.template_alignment import apply_template_alignment
from src.algorithm.template.template import Template
from src.core.processed_sheet import ProcessedSheet
from src.core.run_log.detect_rendezvous import wait_for_detect_rendezvous
from src.core.run_log.emit_flags import should_emit_run_events
from src.core.run_log.kinds import (
    KIND_FILE_EVALUATION,
    KIND_FILE_EVALUATION_ANSWER_MATCHING,
    KIND_FILE_EVALUATION_EXPLANATION,
    KIND_FILE_EVALUATION_SCORE_CALCULATION,
    KIND_FILE_LOCATED,
    KIND_FILE_PREPROCESSING,
    KIND_FILE_READ_IMAGE,
    KIND_FILE_TEMPLATE_ALIGNMENT,
)
from src.core.run_log.plant_bays import SPLIT_BAY
from src.core.run_log.preprocessor_preview import write_sheet_image_preview
from src.core.run_log.trace import EventTrace, optional_span
from src.core.sheet_diagnosis import (
    SheetDiagnosis,
    build_detection_diagnosis,
    build_image_read_diagnosis,
)
from src.core.sheet_overlay import overlay_from_interpretations
from src.core.sheet_result import SheetResult
from src.processors.exceptions import SheetDetectionError
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils import constants
from src.utils.exceptions import InputConfigurationError
from src.utils.file import PathUtils
from src.utils.image import ImageReadError, ImageUtils
from src.utils.logger import logger
from src.utils.logging_context import bind_logging_context
from src.utils.parsing import open_config_with_defaults
from src.utils.sheet_context import SheetContext

if TYPE_CHECKING:
    from cv2.typing import MatLike
    from dotmap import DotMap

    from src.algorithm.evaluation.evaluation_config_for_set import (
        EvaluationConfigForSet,
    )


def require_existing_file(path: Path | str, file_label: str) -> Path:
    resolved_path = Path(path)
    if not resolved_path.is_file():
        msg = f"{file_label} not found: {resolved_path}"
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
    return process_sheet_from_paths(
        image=image,
        template_json=template_json,
        config_json=config_json,
        evaluation_json=evaluation_json,
        output_dir=output_dir,
        output_mode=output_mode,
        timeout_seconds=timeout_seconds,
    ).result


def process_sheet_from_paths(  # noqa: PLR0913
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
    sheet_context: SheetContext, template: Template, file_number: int | None
) -> tuple[MatLike | None, MatLike | None, Template, SheetDiagnosis | None]:
    """Read and preprocess one sheet, retaining an actionable failure diagnosis."""
    file_path = sheet_context.file_path
    tuning_config = template.tuning_config
    trace = sheet_context.event_trace
    try:
        # Belt order is ingress → pp.* → detect; stay on ingress through read.
        _emit_located(trace, bay="ingress", junction="file_start")
        _emit_located(trace, bay="ingress", junction="read_image")
        with optional_span(trace, KIND_FILE_READ_IMAGE):
            gray_image, colored_image = ImageUtils.read_image_util(
                file_path, tuning_config
            )
    except ImageReadError as error:
        logger.error(f"Unable to read sheet image '{file_path}': {error}")
        return None, None, template, build_image_read_diagnosis(error)

    counter_prefix = f"({file_number}) " if file_number is not None else ""
    logger.info(
        f"{counter_prefix}Opening image: \t'{file_path}'\tResolution: {gray_image.shape}"
    )
    sheet_context.debug_images.append_save_image(
        "Input Image", range(1, 7), gray_image, colored_image
    )

    try:
        # Preprocessors emit their own pp.* located events; do not jump to detect yet.
        _emit_located(trace, bay="ingress", junction="preprocessing")
        preprocessing_attrs: dict[str, object] = {}
        with optional_span(trace, KIND_FILE_PREPROCESSING, attrs=preprocessing_attrs):
            gray_image, colored_image, template = template.apply_preprocessors(
                sheet_context, gray_image, colored_image
            )
            if sheet_context.preprocessor_preview_dir is not None:
                sheet_stem = PathUtils.remove_non_utf_characters(file_path.stem)
                preprocessing_attrs.update(
                    write_sheet_image_preview(
                        gray_image,
                        preview_dir=sheet_context.preprocessor_preview_dir,
                        sheet_stem=sheet_stem or "sheet",
                    )
                )
        _emit_located(trace, bay=SPLIT_BAY, junction="post_preprocessing")
        wait_for_detect_rendezvous(sheet_context)
    except SheetDetectionError as error:
        logger.error(f"Sheet not detected in '{file_path}': {error}")
        return None, None, template, build_detection_diagnosis(error)

    if "gray_alignment_image" in template.alignment:
        sheet_context.validate_deadline("template alignment")
        _emit_located(trace, bay=SPLIT_BAY, junction="template_alignment")
        with optional_span(trace, KIND_FILE_TEMPLATE_ALIGNMENT):
            gray_image, colored_image, template = apply_template_alignment(
                gray_image, colored_image, template, tuning_config
            )
    sheet_context.validate_deadline("geometry corrector")
    geometry_settings = getattr(
        getattr(getattr(tuning_config, "extensions", None), "training", None),
        "geometry_corrector",
        None,
    )
    if geometry_settings is not None and bool(
        getattr(geometry_settings, "enabled", False)
    ):
        # Lazy import: keep classical path free of src.ml.*; also avoids a
        # sample_sheets → load_tuning_config cycle with this module.
        from src.ml.pipeline_corrector import (  # noqa: PLC0415
            apply_geometry_corrector_if_enabled,
        )

        template = apply_geometry_corrector_if_enabled(template, gray_image)
    return gray_image, colored_image, template, None


def build_failed_preprocessing_sheet(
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
        field_events=[],
    )


def _fill_score_calculation_attrs(
    score_attrs: dict[str, object],
    *,
    score: float,
    evaluation_meta: dict[str, Any] | None,
    evaluation_config_for_response: EvaluationConfigForSet,
) -> None:
    """Populate score_calculation finish attrs for the evaluate scoreboard."""
    score_attrs["score"] = round(float(score), 4)
    if not isinstance(evaluation_meta, dict):
        return
    questions_meta = evaluation_meta.get("questions_meta")
    if isinstance(questions_meta, dict):
        score_attrs["question_count"] = len(questions_meta)
    section_scores = evaluation_meta.get("section_scores")
    if isinstance(section_scores, list) and section_scores:
        score_attrs["section_scores"] = section_scores
    answers_summary = evaluation_meta.get("formatted_answers_summary")
    if isinstance(answers_summary, str) and answers_summary:
        score_attrs["answers_summary"] = answers_summary
    verdict_counts = getattr(
        evaluation_config_for_response, "schema_verdict_counts", None
    )
    if isinstance(verdict_counts, dict) and verdict_counts:
        score_attrs["verdict_counts"] = {
            str(key): int(value) for key, value in verdict_counts.items()
        }


def evaluate_sheet_response(
    evaluation_config: EvaluationConfig | None,
    concatenated_omr_response: dict[str, str],
    file_path: Path,
    *,
    event_trace: EventTrace | None = None,
) -> tuple[float | None, dict[str, Any] | None, EvaluationConfigForSet | None]:
    """Returns (score, evaluation_meta, evaluation_config_for_response), all None if unmatched."""
    if evaluation_config is None:
        return None, None, None
    with optional_span(event_trace, KIND_FILE_EVALUATION) as evaluation_span:
        _emit_located(event_trace, bay="evaluate", junction="evaluation")
        with optional_span(
            event_trace,
            KIND_FILE_EVALUATION_ANSWER_MATCHING,
            parent_id=evaluation_span,
        ):
            evaluation_config_for_response = (
                evaluation_config.get_evaluation_config_for_response(
                    concatenated_omr_response, file_path
                )
            )
        if evaluation_config_for_response is None:
            return None, None, None
        # Mutable attrs: open_span copies the same dict onto the finish event.
        score_attrs: dict[str, object] = {}
        with optional_span(
            event_trace,
            KIND_FILE_EVALUATION_SCORE_CALCULATION,
            parent_id=evaluation_span,
            attrs=score_attrs,
        ) as score_span:
            score, evaluation_meta = evaluate_concatenated_response(
                concatenated_omr_response,
                evaluation_config_for_response,
                event_trace=event_trace,
                parent_id=score_span,
            )
            _fill_score_calculation_attrs(
                score_attrs,
                score=float(score),
                evaluation_meta=evaluation_meta,
                evaluation_config_for_response=evaluation_config_for_response,
            )
        evaluation_config_for_response.show_explanation()
        if event_trace is not None:
            explanation_attrs: dict[str, object] = {
                "has_meta": True,
                "explanation_ready": 1.0,
                "score": score_attrs["score"],
            }
            for key in ("question_count", "verdict_counts", "section_scores"):
                if key in score_attrs:
                    explanation_attrs[key] = score_attrs[key]
            event_trace.add_instant_event(
                KIND_FILE_EVALUATION_EXPLANATION,
                parent_id=evaluation_span,
                attrs=explanation_attrs,
            )
        return score, evaluation_meta, evaluation_config_for_response


def process_sheet_with_template(  # noqa: PLR0913
    *,
    file_path: Path,
    template: Template,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
    file_number: int | None = None,
    deadline: float | None = None,
    event_trace: EventTrace | None = None,
    detect_rendezvous: object | None = None,
) -> ProcessedSheet:
    """Per-file session over an already-built template (immutable geometry reuse).

    deadline is a time.monotonic() value; SheetTimeoutError is raised once it passes.
    Pass ``event_trace`` to stream into a live sink (parallel directory runs).
    """
    file_id = str(PathUtils.remove_non_utf_characters(file_path.name))
    with bind_logging_context(sheet_id=file_id):
        return _run_sheet_pipeline(
            file_path=file_path,
            file_id=file_id,
            template=template,
            evaluation_config=evaluation_config,
            output_mode=output_mode,
            file_number=file_number,
            deadline=deadline,
            event_trace=event_trace,
            detect_rendezvous=detect_rendezvous,
        )


def _run_sheet_pipeline(  # noqa: PLR0913
    *,
    file_path: Path,
    file_id: str,
    template: Template,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
    file_number: int | None,
    deadline: float | None,
    event_trace: EventTrace | None,
    detect_rendezvous: object | None = None,
) -> ProcessedSheet:
    sheet_context = SheetContext.create_for_file(
        file_path, template.tuning_config, deadline, sheet_id=file_id
    )
    emit_events = should_emit_run_events(template.tuning_config.outputs)
    if event_trace is not None:
        sheet_context.event_trace = event_trace
    else:
        # Disabled traces no-op inside ``_append_event`` (no per-call-site gates).
        sheet_context.event_trace = EventTrace(sheet_id=file_id, enabled=emit_events)
    sheet_context.detect_rendezvous = detect_rendezvous
    # Preprocessor pre|post miniatures only when the active trace will record attrs.
    active_trace = sheet_context.event_trace
    if active_trace is not None and getattr(active_trace, "enabled", True):
        preview_dir_override = os.environ.get("OMR_PP_PREVIEW_DIR") or os.environ.get(
            "OMR_CROP_PREVIEW_DIR"
        )
        if preview_dir_override:
            sheet_context.preprocessor_preview_dir = Path(preview_dir_override)
        else:
            sheet_context.preprocessor_preview_dir = (
                template.directory_handler.path_utils.output_dir
                / "FactoryPreprocessorPreviews"
            )
    gray_image, colored_image, template, diagnosis = read_and_preprocess_sheet(
        sheet_context, template, file_number
    )
    if gray_image is None:
        if diagnosis is None:
            msg = "Undetected sheet must include a diagnosis"
            raise RuntimeError(msg)
        undetected = build_failed_preprocessing_sheet(file_id, template, diagnosis)
        undetected.field_events = sheet_context.event_trace.get_events()
        return undetected

    sheet_context.validate_deadline("detection")
    concatenated_omr_response, raw_omr_response = template.read_omr_response(
        gray_image,
        colored_image,
        file_path,
        event_trace=sheet_context.event_trace,
    )
    if template.template_file_runner.last_field_events:
        sheet_context.event_trace.merge_events(
            list(template.template_file_runner.last_field_events)
        )
    (
        is_multi_marked,
        is_identifier_multi_marked,
        field_id_to_interpretation,
    ) = template.get_omr_metrics_for_file(str(file_path))
    score, evaluation_meta, evaluation_config_for_response = evaluate_sheet_response(
        evaluation_config,
        concatenated_omr_response,
        file_path,
        event_trace=sheet_context.event_trace,
    )
    output_omr_response = (
        raw_omr_response
        if output_mode == constants.OUTPUT_MODES.MODERATION
        else concatenated_omr_response
    )
    artifact_paths = {"marked_dir": str(template.get_save_marked_dir())}

    sheet_result = SheetResult(
        file_id=file_id,
        response=dict(output_omr_response),
        raw_response=dict(raw_omr_response),
        score=score,
        is_multi_marked=bool(is_multi_marked),
        is_identifier_multi_marked=bool(is_identifier_multi_marked),
        error_code=None,
        artifact_paths=artifact_paths,
        evaluation_meta=evaluation_meta,
        overlay=overlay_from_interpretations(field_id_to_interpretation),
    )
    return ProcessedSheet(
        result=sheet_result,
        template=template,
        gray_image=gray_image,
        colored_image=colored_image,
        field_id_to_interpretation=field_id_to_interpretation,
        evaluation_config_for_response=evaluation_config_for_response,
        field_events=sheet_context.event_trace.get_events(),
    )


def _emit_located(trace: EventTrace | None, *, bay: str, junction: str) -> None:
    """Coarse plant bay for factory3d (decision 24); ``attrs.bay`` is a topology id."""
    if trace is None:
        return
    trace.add_instant_event(KIND_FILE_LOCATED, attrs={"bay": bay, "junction": junction})
