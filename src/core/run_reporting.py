# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from time import time
from typing import TYPE_CHECKING, Any

from rich.table import Table

from src.schemas.constants import DEFAULT_ANSWERS_SUMMARY_FORMAT_STRING
from src.utils.debug_images import DebugLevel
from src.utils.file import PathUtils
from src.utils.logger import console, logger

if TYPE_CHECKING:
    from pathlib import Path

    from dotmap import DotMap

    from src.algorithm.evaluation.evaluation_config import EvaluationConfig
    from src.algorithm.template.template import Template
    from src.core.estimate_run import RunEstimate
    from src.core.processed_sheet import ProcessedSheet
    from src.core.sheet_result import SheetResult


def print_config_summary(  # noqa: PLR0913
    curr_dir: Path,
    omr_files: list[Path],
    template: Template,
    local_config_path: Path,
    evaluation_config: EvaluationConfig | None,
    args: dict[str, Any],
) -> None:
    logger.info("")
    table = Table(title="Current Configurations", show_header=False, show_lines=False)
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")
    table.add_row("Directory Path", f"{curr_dir}")
    table.add_row("Count of Images", f"{len(omr_files)}")
    table.add_row("Debug Mode ", "ON" if args["debug"] else "OFF")
    table.add_row("Output Mode ", template.tuning_config.outputs.output_mode)
    table.add_row("Set Layout Mode ", "ON" if args["setLayout"] else "OFF")
    table.add_row(
        "Markers Detection",
        "ON" if "CropOnMarkers" in template.get_pre_processor_names() else "OFF",
    )
    table.add_row("Detected Template Path", f"{template.path}")
    if local_config_path:
        table.add_row("Detected Local Config", f"{local_config_path}")
    if evaluation_config:
        table.add_row("Detected Evaluation Config", f"{evaluation_config}")

    table.add_row(
        "Detected pre-processors",
        f"{template.get_pre_processor_names()}",
    )
    table.add_row("Processing Image Shape", f"{template.get_processing_image_shape()}")

    console.print(table, justify="center")


def print_run_estimate(run_estimate: RunEstimate) -> None:
    table = Table(title="Run Estimate (rough)", show_header=True, show_lines=False)
    for column_name in (
        "Field Type",
        "Fields",
        "Device",
        "Warmup (s)",
        "Per Sheet (s)",
    ):
        table.add_column(column_name, style="cyan")
    for estimate in run_estimate.field_type_estimates:
        table.add_row(
            estimate.field_detection_type,
            f"{estimate.field_count}",
            estimate.compute_device,
            f"{estimate.warmup_seconds:.2f}",
            f"{estimate.seconds_per_sheet:.3f}",
        )
    table.add_row(
        "Total",
        f"{run_estimate.sheet_count} sheets",
        "",
        f"{run_estimate.warmup_seconds:.2f}",
        f"{run_estimate.seconds_per_sheet:.3f}",
        style="magenta",
    )
    table.caption = f"Expected total: ~{run_estimate.total_seconds:.1f}s"
    console.print(table, justify="center")
    if run_estimate.missing_modules:
        logger.warning(
            f"Missing optional modules for this template: {list(run_estimate.missing_modules)}"
        )


def get_sheet_score(sheet_result: SheetResult) -> float:
    return 0 if sheet_result.score is None else sheet_result.score


def log_sheet_result(
    processed: ProcessedSheet, file_path: Path, files_counter: int
) -> None:
    sheet_result = processed.result
    file_id = PathUtils.remove_non_utf_characters(file_path.name)
    evaluation_config_for_response = processed.evaluation_config_for_response
    if evaluation_config_for_response is None:
        logger.info(f"Read Response: \n{sheet_result.response}")
        logger.info(f"(/{files_counter}) Processed file: '{file_id}'")
        return

    if not evaluation_config_for_response.should_explain_scoring:
        logger.info(f"Read Response: \n{sheet_result.response}")
    default_answers_summary, *_ = (
        evaluation_config_for_response.get_formatted_answers_summary(
            DEFAULT_ANSWERS_SUMMARY_FORMAT_STRING
        )
    )
    logger.info(
        f"(/{files_counter}) Graded with score: "
        f"{round(get_sheet_score(sheet_result), 2)}\t "
        f"{default_answers_summary} \t file: '{file_id}'"
    )


def print_stats(start_time: float, files_counter: int, tuning_config: DotMap) -> None:
    elapsed_seconds = max(1, round(time() - start_time, 2))
    log = logger.info
    log("")
    log(f"{'Total file(s) processed': <27}: {files_counter}")

    if files_counter <= 0:
        log("\nNo sheets were processed in this directory.")
        return

    if tuning_config.outputs.show_image_level <= 0:
        log(
            f"\nFinished Checking {files_counter} file(s) in {round(elapsed_seconds, 1)} seconds i.e. ~{round(elapsed_seconds / 60, 1)} minute(s)."
        )
        log(
            f"{'OMR Processing Rate': <27}: \t ~ {round(elapsed_seconds / files_counter, 2)} seconds/OMR"
        )
        log(
            f"{'OMR Processing Speed': <27}: \t ~ {round((files_counter * 60) / elapsed_seconds, 2)} OMRs/minute"
        )
    else:
        log(f"\n{'Total script time': <27}: {elapsed_seconds} seconds")


def print_visuals_tip(tuning_config: DotMap) -> None:
    if tuning_config.outputs.show_image_level <= DebugLevel.RESULTS:
        logger.info(
            f"\nTip: To see some awesome visuals, increase `outputs.show_image_level` in your config: '{tuning_config.path}'"
        )
