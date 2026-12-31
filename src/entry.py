# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.algorithm.template.template import Template
from src.core.directory_runner import (
    append_row,
    export_sheet_artifacts,
    get_parallel_worker_count,
    process_directory_files,
    process_in_input_order,
    process_resolved_files,
    record_sheet_row,
    write_directory_share_gif,
)
from src.core.estimate_run import estimate_run
from src.core.process_sheet import process_sheet_with_template
from src.core.run_reporting import (
    print_config_summary,
    print_run_estimate,
    print_visuals_tip,
)
from src.core.template_preview import draw_template_preview
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils import constants
from src.utils.folder_plan import omr_file_names
from src.utils.interaction import InteractionUtils
from src.utils.logger import logger
from src.utils.parsing import open_config_with_defaults
from src.utils.runtime_profile import require_capability

if TYPE_CHECKING:
    from dotmap import DotMap

# Re-export sheet-loop helpers for callers that historically imported from entry.
__all__ = [
    "append_row",
    "collect_excluded_sheet_paths",
    "collect_omr_files",
    "entry_point",
    "export_sheet_artifacts",
    "get_parallel_worker_count",
    "process_directory_files",
    "process_directory_wise",
    "process_in_input_order",
    "process_resolved_files",
    "process_sheet_with_template",
    "record_sheet_row",
    "write_directory_share_gif",
]


def entry_point(input_dir: Path, args: dict) -> None:
    if not input_dir.exists():
        msg = f"Given input directory does not exist: '{input_dir}'"
        raise FileNotFoundError(msg)
    curr_dir = input_dir
    return process_directory_wise(input_dir, curr_dir, args)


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
    subdirs = [path for path in curr_dir.iterdir() if path.is_dir()]
    omr_files = collect_omr_files(curr_dir)

    local_evaluation_config = load_local_evaluation_config(
        curr_dir, args, template, tuning_config, local_template_path
    )
    if local_evaluation_config is not None:
        evaluation_config = local_evaluation_config

    excluded_files = collect_excluded_sheet_paths(template, evaluation_config)
    omr_files = [
        omr_file for omr_file in omr_files if omr_file.resolve() not in excluded_files
    ]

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
    for subdir in subdirs:
        process_directory_wise(
            root_dir,
            subdir,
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
    file_names = [path.name for path in curr_dir.iterdir() if path.is_file()]
    omr_files = [
        curr_dir / name for name in omr_file_names(file_names, include_pdf=True)
    ]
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
        require_capability("supports_set_layout_roi", feature="setLayout mode")
        show_template_in_set_layout_mode(omr_files, template)
        return

    if tuning_config.outputs.show_run_estimate:
        print_run_estimate(estimate_run(template, len(omr_files)))
    process_resolved_files(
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
