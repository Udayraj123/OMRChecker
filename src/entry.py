# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from time import time

from dotmap import DotMap

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.template.template import Template
from src.core.checked_sheet import apply_checked_watermark, draw_checked_images
from src.core.estimate_run import estimate_run
from src.core.process_sheet import process_sheet_with_template
from src.core.processed_sheet import ProcessedSheet
from src.core.run_reporting import (
    get_sheet_score,
    log_sheet_result,
    print_config_summary,
    print_run_estimate,
    print_stats,
    print_visuals_tip,
)
from src.core.template_preview import draw_template_preview
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils import constants
from src.utils.debug_images import DebugLevel
from src.utils.env import env
from src.utils.file import PathUtils
from src.utils.image import ImageUtils
from src.utils.interaction import InteractionUtils
from src.utils.logger import logger
from src.utils.parsing import open_config_with_defaults
from src.utils.share_gif import create_share_gif_from_checked_dir


def entry_point(input_dir: Path, args: dict) -> None:
    if not input_dir.exists():
        msg = f"Given input directory does not exist: '{input_dir}'"
        raise FileNotFoundError(msg)
    curr_dir = input_dir
    return process_directory_wise(input_dir, curr_dir, args)


# TODO: move into template.directory_handler?
# Recursive function to process directory-wise files
def process_directory_wise(  # noqa: PLR0913
    root_dir: Path,
    curr_dir: Path,
    args: dict,
    template: Template | None = None,
    # TODO: a custom class for tuning_config
    tuning_config: DotMap = CONFIG_DEFAULTS,
    evaluation_config: EvaluationConfig | None = None,
) -> None:
    # Update local tuning_config (in current recursion stack)
    local_config_path = curr_dir.joinpath(constants.CONFIG_FILENAME)
    if local_config_path.exists():
        tuning_config = open_config_with_defaults(local_config_path, args)
        logger.set_log_levels(tuning_config.outputs.show_logs_by_type)

    # Update local template (in current recursion stack)
    local_template_path = curr_dir.joinpath(constants.TEMPLATE_FILENAME)
    if local_template_path.exists():
        template = Template(
            local_template_path,
            # TODO: reduce coupling between config and template (or merge them)
            tuning_config,
        )
    subdirs = [d for d in curr_dir.iterdir() if d.is_dir()]
    omr_files = collect_omr_files(curr_dir)

    local_evaluation_config = load_local_evaluation_config(
        curr_dir, args, template, tuning_config, local_template_path
    )
    if local_evaluation_config is not None:
        evaluation_config = local_evaluation_config

    excluded_files = collect_excluded_sheet_paths(template, evaluation_config)
    omr_files = [f for f in omr_files if f.resolve() not in excluded_files]

    if omr_files:
        process_omr_files_in_directory(
            root_dir,
            curr_dir,
            omr_files,
            args,
            template,
            tuning_config,
            evaluation_config,
            local_config_path,
        )
    elif not subdirs:
        # Each subdirectory should have images or should be non-leaf
        logger.info(
            f"No valid images or sub-folders found in '{curr_dir}'. Empty directories not allowed."
        )
        return

    # recursively process sub-folders
    for d in subdirs:
        process_directory_wise(
            root_dir,
            d,
            args,
            template,
            tuning_config,
            evaluation_config,
        )


def collect_excluded_sheet_paths(
    template: Template | None, evaluation_config: EvaluationConfig | None
) -> set[Path]:
    excluded: set[Path] = set()
    if template is not None:
        excluded.update(Path(path).resolve() for path in template.get_exclude_files())
    if evaluation_config is not None:
        excluded.update(
            Path(path).resolve() for path in evaluation_config.get_exclude_files()
        )
    return excluded


def collect_omr_files(curr_dir: Path) -> list[Path]:
    extensions = (
        "*.[pP][nN][gG]",
        "*.[jJ][pP][gG]",
        "*.[jJ][pP][eE][gG]",
        "*.[pP][dD][fF]",
    )
    omr_files = sorted(f for extension in extensions for f in curr_dir.glob(extension))
    return [Path(PurePosixPath(omr_file).as_posix()) for omr_file in omr_files]


def load_local_evaluation_config(
    curr_dir: Path,
    args: dict,
    template: Template | None,
    tuning_config: DotMap,
    local_template_path: Path,
) -> EvaluationConfig | None:
    local_evaluation_path = curr_dir.joinpath(constants.EVALUATION_FILENAME)
    # setLayout mode never evaluates
    if args["setLayout"] or not local_evaluation_path.exists():
        return None
    if not local_template_path.exists():
        logger.warning(
            f"Found an evaluation file without a parent template file: {local_evaluation_path}"
        )
    return EvaluationConfig(curr_dir, local_evaluation_path, template, tuning_config)


def process_omr_files_in_directory(  # noqa: PLR0913
    root_dir: Path,
    curr_dir: Path,
    omr_files: list[Path],
    args: dict,
    template: Template | None,
    tuning_config: DotMap,
    evaluation_config: EvaluationConfig | None,
    local_config_path: Path,
) -> None:
    if not template:
        logger.error(
            f"Found images, but no template in the directory tree \
            of '{curr_dir}'. \nPlace {constants.TEMPLATE_FILENAME} in the \
            appropriate directory."
        )
        # TODO: restore support for --default-template flag
        msg = f"No template file found in the directory tree of {curr_dir}"
        raise FileNotFoundError(msg)

    output_dir = Path(args["output_dir"], curr_dir.relative_to(root_dir))
    # Reset all mutations to the template, and setup output directories
    template.reset_and_setup_for_directory(output_dir)
    print_config_summary(
        curr_dir, omr_files, template, local_config_path, evaluation_config, args
    )
    if args["setLayout"]:
        show_template_in_set_layout_mode(omr_files, template)
        return

    if tuning_config.outputs.show_run_estimate:
        print_run_estimate(estimate_run(template, len(omr_files)))
    process_directory_files(
        omr_files,
        template,
        tuning_config,
        evaluation_config,
        tuning_config.outputs.output_mode,
    )
    print_visuals_tip(tuning_config)


def show_template_in_set_layout_mode(omr_files, template) -> None:
    for file_path in omr_files:
        # Size is template_dimensions
        InteractionUtils.show_for_roi(
            f"Template Layout: {file_path.name}",
            draw_template_preview(template, file_path),
        )


# Non-recursive function that processes a single directory
# TODO: move into template.directory_handler/directory_runner
def process_directory_files(
    omr_files,
    template: Template,
    tuning_config,
    evaluation_config,
    output_mode,
) -> None:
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


def write_directory_share_gif(template: Template, tuning_config: DotMap) -> None:
    share_gif = tuning_config.outputs.get("share_gif")
    if share_gif is None or not share_gif.get("enabled", False):
        return
    checked_dir = template.get_save_marked_dir()
    if checked_dir is None:
        return
    output_dir = template.directory_handler.path_utils.output_dir
    create_share_gif_from_checked_dir(
        checked_dir,
        output_dir.joinpath("share.gif"),
        share_gif,
        tuning_config.outputs.get("watermark"),
    )


def get_parallel_worker_count(tuning_config: DotMap, file_count: int) -> int:
    worker_count = min(tuning_config.processing.max_parallel_workers, file_count)
    opens_windows = tuning_config.outputs.show_image_level > 0 or any(
        tuning_config.outputs.show_preprocessors_diff.values()
    )
    if worker_count > 1 and opens_windows and not env.OMR_CHECKER_CONTAINER:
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
    processed: ProcessedSheet, file_path: Path, tuning_config, output_mode
) -> None:
    sheet_template = processed.template
    evaluation_meta = processed.result.evaluation_meta
    evaluation_config_for_response = processed.evaluation_config_for_response
    file_id = PathUtils.remove_non_utf_characters(file_path.name)

    if evaluation_config_for_response is not None:
        evaluation_config_for_response.export_explanation_csv(file_path)

    save_marked_dir = sheet_template.get_save_marked_dir()
    final_marked, colored_final_marked = draw_checked_images(processed, output_mode)

    if (
        tuning_config.outputs.save_detections
        and save_marked_dir is not None
        and final_marked is not None
    ):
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
    processed: ProcessedSheet, file_path: Path, files_counter: int, tuning_config
) -> None:
    sheet_result = processed.result
    file_name = PathUtils.remove_non_utf_characters(file_path.name)
    if sheet_result.error_code == constants.ERROR_CODES.NO_MARKER_ERR:
        record_error_row(processed.template, file_path, file_name)
    elif sheet_result.is_identifier_multi_marked or (
        sheet_result.is_multi_marked
        and tuning_config.outputs.filter_out_multimarked_files
    ):
        reason = (
            "identifier field"
            if sheet_result.is_identifier_multi_marked
            else "multi-marked"
        )
        logger.info(f"[{files_counter}] Found {reason} file: '{file_name}'")
        record_multi_marked_row(processed, file_path, file_name)
    else:
        record_result_row(processed, file_path, file_name)


def record_error_row(sheet_template: Template, file_path: Path, file_name: str) -> None:
    output_file_path = sheet_template.get_errors_dir().joinpath(file_name)
    sheet_template.directory_handler.append_sheet_row(
        "Errors",
        [
            file_name,
            PathUtils.to_csv_str(file_path),
            PathUtils.to_csv_str(output_file_path),
            "NA",
            *sheet_template.get_empty_response_array(),
        ],
    )


def record_result_row(
    processed: ProcessedSheet, file_path: Path, file_name: str
) -> None:
    sheet_template, sheet_result = processed.template, processed.result
    omr_response_array = sheet_template.get_response_array(sheet_result.response)
    output_file_path = PathUtils.to_csv_str(
        sheet_template.get_save_marked_dir().joinpath(file_name)
    )
    sheet_template.directory_handler.append_sheet_row(
        "Results",
        [
            file_name,
            PathUtils.to_csv_str(file_path),
            output_file_path,
            get_sheet_score(sheet_result),
            *omr_response_array,
        ],
    )


def record_multi_marked_row(
    processed: ProcessedSheet, file_path: Path, file_name: str
) -> None:
    sheet_template = processed.template
    omr_response_array = sheet_template.get_response_array(processed.result.response)
    output_file_path = PathUtils.to_csv_str(
        sheet_template.get_multi_marked_dir().joinpath(file_name)
    )
    sheet_template.directory_handler.append_sheet_row(
        "MultiMarked",
        [
            file_name,
            PathUtils.to_csv_str(file_path),
            output_file_path,
            "NA",
            *omr_response_array,
        ],
    )
