# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from csv import QUOTE_NONNUMERIC
from time import localtime, strftime
from typing import TYPE_CHECKING

import pandas as pd

from src.utils.constants import OUTPUT_MODES
from src.utils.file import PathUtils
from src.utils.folder_plan import (
    manual_file_name,
    results_file_name,
    sheet_header,
)
from src.utils.logger import logger

if TYPE_CHECKING:
    from pathlib import Path


# Process files + directory
class TemplateDirectoryHandler:
    def __init__(self, template) -> None:
        self.template = template

    def reset_path_utils(self, output_dir: Path, output_mode) -> None:
        if output_mode == OUTPUT_MODES.SET_LAYOUT:
            logger.info("Note: Skipped files creation in setLayout mode")
            return

        # Override the paths utils
        self.path_utils = PathUtils(output_dir)
        self.path_utils.create_output_directories()
        self.setup_outputs_namespace(output_mode)

    def setup_outputs_namespace(self, output_mode) -> None:
        logger.info("Checking Files...")
        self.omr_response_columns = (
            sorted(self.template.all_parsed_labels)
            if output_mode == OUTPUT_MODES.MODERATION
            else self.template.output_columns
        )

        # Include current output paths
        self.empty_response_array = [""] * len(self.omr_response_columns)

        self.sheet_columns = sheet_header(self.omr_response_columns)

        time_now_hrs = strftime("%I%p", localtime())
        self.output_file_paths: dict[str, Path] = {
            "Results": self.path_utils.results_dir / results_file_name(time_now_hrs),
            "MultiMarked": self.path_utils.manual_dir / manual_file_name("MultiMarked"),
            "Errors": self.path_utils.manual_dir / manual_file_name("Errors"),
        }

        for file_path in self.output_file_paths.values():
            if not file_path.exists():
                logger.info(f"Created new file: '{file_path}'")
                # Create Header Columns
                pd.DataFrame([self.sheet_columns], dtype=str).to_csv(
                    file_path,
                    mode="a",
                    quoting=QUOTE_NONNUMERIC,
                    header=False,
                    index=False,
                )
            else:
                logger.info(f"Present : appending to '{file_path}'")

    def append_sheet_row(self, file_key: str, sheet_row: list) -> None:
        pd.DataFrame(sheet_row, dtype=str).T.to_csv(
            self.output_file_paths[file_key],
            mode="a",
            quoting=QUOTE_NONNUMERIC,
            header=False,
            index=False,
        )

    def get_empty_response_array(self):
        return self.empty_response_array
