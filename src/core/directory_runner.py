# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-directory sheet loop shared by the CLI entry and browser hosts.

Native-only extras (PDF expand refusal, share.gif, parallel workers, setLayout)
are gated by ``runtime_profile`` inside these helpers and in ``src.entry``.
"""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from time import perf_counter, time
from typing import TYPE_CHECKING

from src.core.checked_sheet import apply_checked_watermark, draw_checked_images
from src.core.metrics.listener import serve_metrics
from src.core.metrics.registry import RUN_METRICS
from src.core.metrics.telemetry import DEFAULT_TELEMETRY
from src.core.process_sheet import process_sheet_with_template
from src.core.run_log.confusion_counts import project_confusion_counts
from src.core.run_log.detect_rendezvous import DetectRendezvous
from src.core.run_log.emit_flags import should_emit_run_events
from src.core.run_log.events import (
    project_field_op_counts,
    project_field_op_duration_histogram,
    write_run_events,
)
from src.core.run_log.kinds import (
    KIND_DIRECTORY_LOAD_CONFIG,
    KIND_DIRECTORY_LOAD_EVALUATION_CONFIG,
    KIND_DIRECTORY_LOAD_TEMPLATE,
    KIND_DIRECTORY_SETUP,
    KIND_FILE_LOCATED,
    KIND_FILE_OUTPUT_DRAW,
    KIND_FILE_OUTPUT_GENERATION,
    KIND_FILE_OUTPUT_SAVE_MARKED,
    KIND_FILE_OUTPUT_SAVE_RESULTS,
)
from src.core.run_log.plant_bays import COLLECTOR_BAY
from src.core.run_log.route_attrs import (
    route_attrs_for_processed,
    route_attrs_for_unhandled_exception,
)
from src.core.run_log.trace import EventTrace
from src.core.run_reporting import get_sheet_score, log_sheet_result, print_stats
from src.utils import constants
from src.utils.debug_images import DebugLevel
from src.utils.file import PathUtils
from src.utils.folder_plan import sheet_destination
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.logging_context import bind_logging_context
from src.utils.runtime_profile import get_runtime_capabilities
from src.utils.share_gif import create_share_gif_from_checked_dir
from src.visualizers.replay_html import write_replay_html

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from dotmap import DotMap

    from src.algorithm.evaluation.evaluation_config import EvaluationConfig
    from src.algorithm.template.template import Template
    from src.core.metrics.registry import RunMetrics
    from src.core.metrics.telemetry import RunTelemetry
    from src.core.processed_sheet import ProcessedSheet


def process_resolved_files(  # noqa: PLR0913
    omr_files: list[Path],
    template: Template,
    tuning_config: DotMap,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
    telemetry: RunTelemetry | None = None,
) -> None:
    """Process a flat list of OMR files already resolved for one directory.

    Writes Results/MultiMarked/Errors CSV rows and optional checked artifacts
    through the template's directory_handler (real Paths or a MEMFS mount).
    """
    active_telemetry = DEFAULT_TELEMETRY if telemetry is None else telemetry
    start_time = int(time())
    image_names = {path.name for path in omr_files if path.suffix.lower() != ".pdf"}
    render_dir = template.directory_handler.path_utils.pdf_pages_dir
    sheet_files: list[Path] = []
    for omr_file in omr_files:
        sheet_files.extend(
            ImageUtils.prepare_sheet_images(
                omr_file, tuning_config, render_dir, image_names
            )
        )
    numbered_files = list(enumerate(sheet_files, start=1))
    worker_count = get_parallel_worker_count(tuning_config, len(sheet_files))
    field_workers = get_field_worker_count(tuning_config, worker_count)
    configured_workers = int(tuning_config.processing.max_parallel_workers)
    rendezvous_on = (
        bool(tuning_config.processing.get("rendezvous_at_detect", False))
        and worker_count > 1
        and len(sheet_files) > 1
    )
    active_telemetry.run_started(
        len(sheet_files),
        processing={
            "max_parallel_workers": configured_workers,
            "sheet_workers": worker_count,
            "max_parallel_fields": field_workers,
            "rendezvous_at_detect": rendezvous_on,
        },
    )
    _emit_directory_setup(
        active_telemetry,
        template=template,
        tuning_config=tuning_config,
        evaluation_config=evaluation_config,
    )
    template.template_file_runner.set_max_parallel_fields(field_workers)
    detect_rendezvous = _detect_rendezvous_for_batch(
        tuning_config, worker_count, len(sheet_files)
    )

    def process_numbered_sheet(files_counter: int, file_path: Path) -> ProcessedSheet:
        return _process_sheet_for_directory(
            files_counter=files_counter,
            file_path=file_path,
            template=template,
            evaluation_config=evaluation_config,
            output_mode=output_mode,
            tuning_config=tuning_config,
            telemetry=active_telemetry,
            detect_rendezvous=detect_rendezvous,
        )

    listener_port = tuning_config.processing.metrics_port
    with _metrics_listener(listener_port, active_telemetry.registry):
        for (files_counter, file_path), processed in zip(
            numbered_files,
            process_in_input_order(
                process_numbered_sheet, numbered_files, worker_count
            ),
            strict=True,
        ):
            logger.info("")
            if processed.result.error_code != constants.ERROR_CODES.NO_MARKER_ERR:
                log_sheet_result(processed, file_path, files_counter)
            record_sheet_row(processed, file_path, files_counter, tuning_config)

    active_telemetry.run_closed()
    logger.reset_log_levels()
    print_stats(start_time, len(sheet_files), tuning_config)
    output_dir = template.directory_handler.path_utils.output_dir
    events = active_telemetry.get_events()
    _write_optional_run_artifacts(output_dir, tuning_config, active_telemetry, events)
    write_directory_share_gif(template, tuning_config)


def _process_sheet_for_directory(  # noqa: PLR0913
    *,
    files_counter: int,
    file_path: Path,
    template: Template,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
    tuning_config: DotMap,
    telemetry: RunTelemetry,
    detect_rendezvous: DetectRendezvous | None = None,
) -> ProcessedSheet:
    """One sheet. Events stream live into ``telemetry`` in fire order."""
    sheet_id = str(PathUtils.remove_non_utf_characters(file_path.name))
    with bind_logging_context(sheet_id=sheet_id):
        file_span_id = telemetry.mark_sheet_started(sheet_id=sheet_id)
        started_at = perf_counter()
        span_id_map: dict[str, str] = {}

        def flush(events: list[dict[str, object]]) -> None:
            if events:
                telemetry.append_events(
                    _reparent_root_events(events, file_span_id),
                    span_id_map=span_id_map,
                )

        emit_events = should_emit_run_events(tuning_config.outputs)
        trace = EventTrace.create_for_directory(
            sheet_id,
            live_sink=flush if emit_events else None,
            enabled=emit_events,
        )
        try:
            processed = process_sheet_with_template(
                file_path=file_path,
                template=template,
                evaluation_config=evaluation_config,
                output_mode=output_mode,
                file_number=files_counter,
                event_trace=trace,
                detect_rendezvous=detect_rendezvous,
            )
        except Exception as error:
            if detect_rendezvous is not None:
                detect_rendezvous.close_rendezvous()
            telemetry.mark_sheet_finished(
                "Errors",
                perf_counter() - started_at,
                sheet_id=sheet_id,
                span_id=file_span_id,
                output_path=_errors_output_path(template, file_path),
                route_attrs=route_attrs_for_unhandled_exception(
                    exc_type=type(error).__name__
                ),
            )
            raise
        if processed.result.error_code != constants.ERROR_CODES.NO_MARKER_ERR:
            _record_output_spans(
                trace, processed, file_path, tuning_config, output_mode
            )
            processed.field_events = trace.get_events()
        destination = sheet_destination_for(processed, tuning_config)
        telemetry.mark_sheet_finished(
            destination,
            perf_counter() - started_at,
            sheet_id=sheet_id,
            span_id=file_span_id,
            output_path=sheet_output_path_for(processed, file_path, destination),
            route_attrs=route_attrs_for_processed(processed, destination),
        )
        return processed


def sheet_destination_for(processed: ProcessedSheet, tuning_config: DotMap) -> str:
    sheet_result = processed.result
    return sheet_destination(
        sheet_result.error_code == constants.ERROR_CODES.NO_MARKER_ERR,
        sheet_result.is_identifier_multi_marked,
        sheet_result.is_multi_marked,
        tuning_config.outputs.filter_out_multimarked_files,
    )


def sheet_output_path_for(
    processed: ProcessedSheet, file_path: Path, destination: str
) -> str:
    """Filesystem path written for the sheet (relative to the folder output dir)."""
    file_name = PathUtils.remove_non_utf_characters(file_path.name)
    sheet_template = processed.template
    if destination == "Errors":
        out_dir = sheet_template.get_errors_dir()
    elif destination == "MultiMarked":
        out_dir = sheet_template.get_multi_marked_dir()
    else:
        out_dir = sheet_template.get_save_marked_dir()
    return _relative_output_path(
        out_dir.joinpath(file_name),
        sheet_template.directory_handler.path_utils.output_dir,
    )


def _errors_output_path(template: Template, file_path: Path) -> str:
    file_name = PathUtils.remove_non_utf_characters(file_path.name)
    return _relative_output_path(
        template.get_errors_dir().joinpath(file_name),
        template.directory_handler.path_utils.output_dir,
    )


def _relative_output_path(full_path: Path, output_root: Path) -> str:
    try:
        return PathUtils.to_csv_str(full_path.relative_to(output_root))
    except ValueError:
        return PathUtils.to_csv_str(full_path)


@contextmanager
def _metrics_listener(port: int, registry: RunMetrics | None = None) -> Iterator[None]:
    """Serve /metrics on loopback while the folder runs, when the capability allows it."""
    if port <= 0 or not get_runtime_capabilities().supports_metrics_listener:
        yield
        return
    with serve_metrics(port, RUN_METRICS if registry is None else registry):
        yield


def _write_optional_run_artifacts(
    output_dir: Path,
    tuning_config: DotMap,
    active_telemetry: RunTelemetry,
    events: list[dict[str, object]],
) -> None:
    outputs = tuning_config.outputs
    if (
        outputs.save_run_summary
        or outputs.emit_field_op_counts
        or outputs.emit_field_duration_histogram
        or outputs.emit_confusion_counts
    ):
        summary = dict(active_telemetry.get_snapshot())
        if outputs.emit_field_op_counts:
            summary["field_op_counts"] = project_field_op_counts(events)
        if outputs.emit_field_duration_histogram:
            summary["field_duration_histogram"] = project_field_op_duration_histogram(
                events
            )
        if outputs.emit_confusion_counts:
            summary["confusion_counts"] = project_confusion_counts(events)
        write_run_summary(output_dir, summary)
    if outputs.save_run_events:
        write_run_events(output_dir, events)
        write_replay_html(output_dir, events)


def write_run_summary(output_dir: Path, summary: dict[str, object]) -> None:
    output_dir.joinpath("run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def _emit_directory_setup(
    telemetry: RunTelemetry,
    *,
    template: Template,
    tuning_config: DotMap,
    evaluation_config: EvaluationConfig | None,
) -> None:
    """Record setup spans after loads (paths already resolved for this directory)."""
    directory_span_id = telemetry.directory_span_id
    with telemetry.open_span(
        KIND_DIRECTORY_SETUP, parent_id=directory_span_id
    ) as setup_id:
        with telemetry.open_span(KIND_DIRECTORY_LOAD_TEMPLATE, parent_id=setup_id):
            pass
        with telemetry.open_span(
            KIND_DIRECTORY_LOAD_CONFIG,
            parent_id=setup_id,
            attrs={"path": str(getattr(tuning_config, "path", "config.json"))},
        ):
            pass
        if evaluation_config is not None:
            with telemetry.open_span(
                KIND_DIRECTORY_LOAD_EVALUATION_CONFIG, parent_id=setup_id
            ):
                pass
        _ = template  # template path already bound; span marks the setup step


def _reparent_root_events(
    events: list[dict[str, object]], parent_id: str
) -> list[dict[str, object]]:
    reparented_events: list[dict[str, object]] = []
    for event in events:
        reparented_event = dict(event)
        if reparented_event.get("parent_id") is None:
            reparented_event["parent_id"] = parent_id
        reparented_events.append(reparented_event)
    return reparented_events


def _record_output_spans(
    trace: EventTrace,
    processed: ProcessedSheet,
    file_path: Path,
    tuning_config: DotMap,
    output_mode: str,
) -> None:
    scored = processed.evaluation_config_for_response is not None
    trace.add_instant_event(
        KIND_FILE_LOCATED,
        attrs={
            "bay": "evaluate" if scored else COLLECTOR_BAY,
            "junction": "output_generation",
        },
    )
    with trace.open_span(KIND_FILE_OUTPUT_GENERATION) as output_span:
        with trace.open_span(KIND_FILE_OUTPUT_DRAW, parent_id=output_span):
            export_sheet_artifacts(processed, file_path, tuning_config, output_mode)
        if tuning_config.outputs.save_detections:
            trace.add_instant_event(KIND_FILE_OUTPUT_SAVE_MARKED, parent_id=output_span)
        trace.add_instant_event(KIND_FILE_OUTPUT_SAVE_RESULTS, parent_id=output_span)


# Backward-compatible name used by entry and older call sites.
process_directory_files = process_resolved_files


def write_directory_share_gif(template: Template, tuning_config: DotMap) -> None:
    if not get_runtime_capabilities().supports_share_gif:
        return
    share_gif = tuning_config.outputs.get("share_gif")
    if share_gif is None or not share_gif.get("enabled", False):
        return
    checked_dir = template.get_save_marked_dir()
    output_dir = template.directory_handler.path_utils.output_dir
    create_share_gif_from_checked_dir(
        checked_dir,
        output_dir.joinpath("share.gif"),
        share_gif,
        tuning_config.outputs.get("watermark"),
    )


def _detect_rendezvous_for_batch(
    tuning_config: DotMap,
    worker_count: int,
    sheet_count: int,
) -> DetectRendezvous | None:
    if worker_count <= 1 or sheet_count <= 1:
        return None
    enabled = bool(tuning_config.processing.get("rendezvous_at_detect", False))
    if not enabled:
        return None
    return DetectRendezvous(sheet_count)


def get_parallel_worker_count(tuning_config: DotMap, file_count: int) -> int:
    capabilities = get_runtime_capabilities()
    if not capabilities.supports_parallel_workers:
        return 1
    worker_count = min(tuning_config.processing.max_parallel_workers, file_count)
    opens_windows = tuning_config.outputs.show_image_level > 0 or any(
        tuning_config.outputs.show_preprocessors_diff.values()
    )
    if worker_count > 1 and opens_windows and capabilities.supports_gui_windows:
        logger.warning(
            "Processing sequentially: debug image windows need the main thread"
        )
        return 1
    return max(worker_count, 1)


def get_field_worker_count(tuning_config: DotMap, sheet_worker_count: int) -> int:
    """Field workers stay 1 when sheet workers overlap, or the host forbids pools."""
    capabilities = get_runtime_capabilities()
    if not capabilities.supports_parallel_workers:
        return 1
    field_workers = int(tuning_config.processing.max_parallel_fields)
    if field_workers > 1 and sheet_worker_count > 1:
        logger.warning(
            "Field parallelism disabled while sheet workers are greater than 1"
        )
        return 1
    return max(field_workers, 1)


def process_in_input_order(
    process_numbered_sheet: Callable[[int, Path], ProcessedSheet],
    numbered_files: list[tuple[int, Path]],
    worker_count: int,
) -> Iterator[ProcessedSheet]:
    if worker_count <= 1:
        yield from (
            process_numbered_sheet(*numbered_file) for numbered_file in numbered_files
        )
        return
    # Bounded look-ahead keeps at most 2 * worker_count sheet images in memory
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        pending_futures: deque[Future[ProcessedSheet]] = deque()
        for numbered_file in numbered_files:
            pending_futures.append(
                executor.submit(process_numbered_sheet, *numbered_file)
            )
            if len(pending_futures) >= 2 * worker_count:
                yield pending_futures.popleft().result()
        while pending_futures:
            yield pending_futures.popleft().result()


def export_sheet_artifacts(
    processed: ProcessedSheet,
    file_path: Path,
    tuning_config: DotMap,
    output_mode: str,
) -> None:
    sheet_template = processed.template
    evaluation_meta = processed.result.evaluation_meta
    evaluation_config_for_response = processed.evaluation_config_for_response
    file_id = PathUtils.remove_non_utf_characters(file_path.name)

    if evaluation_config_for_response is not None:
        evaluation_config_for_response.export_explanation_csv(
            file_path, sheet_template.get_evaluations_dir()
        )

    save_marked_dir = sheet_template.get_save_marked_dir()
    final_marked, colored_final_marked = draw_checked_images(processed, output_mode)

    if tuning_config.outputs.save_detections and final_marked is not None:
        final_marked = apply_checked_watermark(final_marked, processed)
        ImageUtils.save_marked_image(save_marked_dir, file_id, final_marked)
        if (
            tuning_config.outputs.colored_outputs_enabled
            and colored_final_marked is not None
        ):
            colored_final_marked = apply_checked_watermark(
                colored_final_marked, processed
            )
            ImageUtils.save_marked_image(
                save_marked_dir.joinpath("colored"), file_id, colored_final_marked
            )

    sheet_template.debug_images.save_image_stacks(
        file_path,
        save_marked_dir,
        stack_level=None,
        images_per_row=5
        if sheet_template.debug_images.is_enabled(DebugLevel.INTERMEDIATES)
        else 4,
    )

    if tuning_config.outputs.save_image_metrics:
        sheet_template.export_omr_metrics_for_file(
            str(file_path), evaluation_meta, processed.field_id_to_interpretation
        )


def record_sheet_row(
    processed: ProcessedSheet,
    file_path: Path,
    file_number: int,
    tuning_config: DotMap,
) -> None:
    sheet_result = processed.result
    sheet_template = processed.template
    file_name = PathUtils.remove_non_utf_characters(file_path.name)
    destination = sheet_destination_for(processed, tuning_config)
    if destination == "Errors":
        append_row(
            sheet_template,
            "Errors",
            file_path,
            file_name,
            sheet_template.get_errors_dir(),
            "NA",
            sheet_template.get_empty_response_array(),
        )
    elif destination == "MultiMarked":
        reason = (
            "identifier field"
            if sheet_result.is_identifier_multi_marked
            else "multi-marked"
        )
        logger.info(f"[{file_number}] Found {reason} file: '{file_name}'")
        append_row(
            sheet_template,
            "MultiMarked",
            file_path,
            file_name,
            sheet_template.get_multi_marked_dir(),
            "NA",
            sheet_template.get_response_array(sheet_result.response),
        )
    else:
        append_row(
            sheet_template,
            "Results",
            file_path,
            file_name,
            sheet_template.get_save_marked_dir(),
            get_sheet_score(sheet_result),
            sheet_template.get_response_array(sheet_result.response),
        )


def append_row(  # noqa: PLR0913
    sheet_template: Template,
    results_file_kind: str,
    file_path: Path,
    file_name: str,
    output_dir: Path,
    score: str | float,
    response_array: list[str],
) -> None:
    output_file_path = PathUtils.to_csv_str(output_dir.joinpath(file_name))
    sheet_template.directory_handler.append_sheet_row(
        results_file_kind,
        [
            file_name,
            PathUtils.to_csv_str(file_path),
            output_file_path,
            score,
            *response_array,
        ],
    )
