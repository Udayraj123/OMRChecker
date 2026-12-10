# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-directory sheet loop shared by the CLI entry and browser hosts.

Native-only extras (PDF expand refusal, share.gif, parallel workers, setLayout)
are gated by ``runtime_profile`` inside these helpers and in ``src.entry``.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from time import time
from typing import TYPE_CHECKING

from src.core.checked_sheet import apply_checked_watermark, draw_checked_images
from src.core.process_sheet import process_sheet_with_template
from src.core.run_reporting import get_sheet_score, log_sheet_result, print_stats
from src.utils import constants
from src.utils.debug_images import DebugLevel
from src.utils.file import PathUtils
from src.utils.folder_plan import sheet_destination
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.runtime_profile import get_runtime_capabilities
from src.utils.share_gif import create_share_gif_from_checked_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from dotmap import DotMap

    from src.algorithm.evaluation.evaluation_config import EvaluationConfig
    from src.algorithm.template.template import Template
    from src.core.processed_sheet import ProcessedSheet


def run_planned_directory(
    omr_files: list[Path],
    template: Template,
    tuning_config: DotMap,
    evaluation_config: EvaluationConfig | None,
    output_mode: str,
) -> None:
    """Process a flat list of OMR files already resolved for one directory.

    Writes Results/MultiMarked/Errors CSV rows and optional checked artifacts
    through the template's directory_handler (real Paths or a MEMFS mount).
    """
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

    def process_numbered_sheet(files_counter: int, file_path: Path) -> ProcessedSheet:
        return process_sheet_with_template(
            file_path=file_path,
            template=template,
            evaluation_config=evaluation_config,
            output_mode=output_mode,
            files_counter=files_counter,
        )

    numbered_files = list(enumerate(sheet_files, start=1))
    worker_count = get_parallel_worker_count(tuning_config, len(sheet_files))
    for (files_counter, file_path), processed in zip(
        numbered_files,
        process_in_input_order(process_numbered_sheet, numbered_files, worker_count),
        strict=True,
    ):
        logger.info("")
        if processed.result.error_code != constants.ERROR_CODES.NO_MARKER_ERR:
            log_sheet_result(processed, file_path, files_counter)
            export_sheet_artifacts(processed, file_path, tuning_config, output_mode)
        record_sheet_row(processed, file_path, files_counter, tuning_config)

    logger.reset_log_levels()
    print_stats(start_time, len(sheet_files), tuning_config)
    write_directory_share_gif(template, tuning_config)


# Backward-compatible name used by entry and older call sites.
process_directory_files = run_planned_directory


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


def process_in_input_order(
    process_item: Callable[[int, Path], ProcessedSheet],
    numbered_items: list[tuple[int, Path]],
    worker_count: int,
) -> Iterator[ProcessedSheet]:
    if worker_count <= 1:
        yield from (process_item(*item) for item in numbered_items)
        return
    # Bounded look-ahead keeps at most 2 * worker_count sheet images in memory
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        pending: deque[Future[ProcessedSheet]] = deque()
        for item in numbered_items:
            pending.append(executor.submit(process_item, *item))
            if len(pending) >= 2 * worker_count:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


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
        evaluation_config_for_response.export_explanation_csv(file_path)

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
        key=None,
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
    files_counter: int,
    tuning_config: DotMap,
) -> None:
    sheet_result = processed.result
    sheet_template = processed.template
    file_name = PathUtils.remove_non_utf_characters(file_path.name)
    destination = sheet_destination(
        sheet_result.error_code == constants.ERROR_CODES.NO_MARKER_ERR,
        sheet_result.is_identifier_multi_marked,
        sheet_result.is_multi_marked,
        tuning_config.outputs.filter_out_multimarked_files,
    )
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
        logger.info(f"[{files_counter}] Found {reason} file: '{file_name}'")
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
    sheet_name: str,
    file_path: Path,
    file_name: str,
    output_dir: Path,
    score: str | float,
    response_array: list[str],
) -> None:
    output_file_path = PathUtils.to_csv_str(output_dir.joinpath(file_name))
    sheet_template.directory_handler.append_sheet_row(
        sheet_name,
        [
            file_name,
            PathUtils.to_csv_str(file_path),
            output_file_path,
            score,
            *response_array,
        ],
    )
