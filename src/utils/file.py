# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import argparse
import json
import os
import string
from csv import QUOTE_NONNUMERIC
from pathlib import Path, PureWindowsPath
from time import localtime, strftime
from typing import Any, ClassVar

import pandas as pd

from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger


def load_json(path, **rest) -> dict[str, Any]:
    try:
        # TODO: see if non-utf characters need to be handled
        with Path.open(path) as f:
            loaded = json.load(f, **rest)
    except json.decoder.JSONDecodeError as error:
        msg = f"Error when loading json file at: '{path}'"
        logger.critical(msg, error)
        raise InputConfigurationError(msg) from None

    return loaded


class Paths:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.save_marked_dir = output_dir.joinpath("CheckedOMRs")
        self.results_dir = output_dir.joinpath("Results")
        self.manual_dir = output_dir.joinpath("Manual")
        self.evaluation_dir = output_dir.joinpath("Evaluation")
        self.errors_dir = self.manual_dir.joinpath("ErrorFiles")
        self.multi_marked_dir = self.manual_dir.joinpath("MultiMarkedFiles")


def setup_dirs_for_paths(paths):
    for save_output_dir in [paths.save_marked_dir]:
        if not os.path.exists(save_output_dir):
            os.makedirs(save_output_dir)
            os.mkdir(save_output_dir.joinpath("stack"))
            os.mkdir(save_output_dir.joinpath("_MULTI_"))
            os.mkdir(save_output_dir.joinpath("_MULTI_", "stack"))
    for save_output_dir in [paths.manual_dir, paths.results_dir, paths.evaluation_dir]:
        if not os.path.exists(save_output_dir):
            os.makedirs(save_output_dir)
    for save_output_dir in [paths.multi_marked_dir, paths.errors_dir]:
        if not os.path.exists(save_output_dir):
            os.makedirs(save_output_dir)


def setup_outputs_for_template(paths, template):
    output_namespace = argparse.Namespace()
    output_namespace.paths = paths
    output_namespace.empty_resp = [""] * len(template.output_columns)
    output_namespace.sheetCols = [
        "file_id",
        "input_path",
        "output_path",
        "score",
        *template.output_columns,
    ]
    output_namespace.OUTPUT_SET = []
    output_namespace.files_obj = {}
    time_now_hours = strftime("%I%p", localtime())
    output_namespace.filesMap = {
        "Results": os.path.join(
            paths.results_dir, f"Results_{time_now_hours}.csv"
        ),
        "MultiMarked": os.path.join(paths.manual_dir, "MultiMarkedFiles.csv"),
        "Errors": os.path.join(paths.manual_dir, "ErrorFiles.csv"),
    }
    for file_key, file_name in output_namespace.filesMap.items():
        output_namespace.files_obj[file_key] = file_name
        if not os.path.exists(file_name):
            pd.DataFrame([output_namespace.sheetCols], dtype=str).to_csv(
                file_name,
                mode="a",
                quoting=QUOTE_NONNUMERIC,
                header=False,
                index=False,
            )
    return output_namespace


class PathUtils:
    printable_chars: ClassVar = set(string.printable)

    @staticmethod
    def remove_non_utf_characters(path_string):
        return "".join(x for x in path_string if x in PathUtils.printable_chars)

    # TODO: add util to skip duplicate files after removing utf-8 encoding

    @staticmethod
    def convert_to_posix_path(path):
        path = os.path.normpath(str(path))
        # TODO: check for this second condition
        if os.path.sep == "\\" or "\\" in path:
            path = PureWindowsPath(path).as_posix()

        return PathUtils.remove_non_utf_characters(path)

    @staticmethod
    def to_csv_str(path: str | Path) -> str:
        """Normalize a path for CSV / log columns (POSIX separators, printable)."""
        return PathUtils.convert_to_posix_path(path)

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.save_marked_dir = output_dir.joinpath("CheckedOMRs")
        self.image_metrics_dir = output_dir.joinpath("ImageMetrics")
        self.results_dir = output_dir.joinpath("Results")
        self.manual_dir = output_dir.joinpath("Manual")
        self.errors_dir = self.manual_dir.joinpath("ErrorFiles")
        self.multi_marked_dir = self.manual_dir.joinpath("MultiMarkedFiles")
        self.evaluations_dir = output_dir.joinpath("Evaluations")
        self.debug_dir = output_dir.joinpath("Debug")
        self.pdf_pages_dir = output_dir.joinpath("PdfPages")

    def create_output_directories(self) -> None:
        logger.info("Checking Directories...")

        if not self.save_marked_dir.exists():
            Path.mkdir(self.save_marked_dir, parents=True)
        # Main output directories
        for save_output_dir in [
            self.save_marked_dir.joinpath("colored"),
            self.save_marked_dir.joinpath("stack"),
            self.save_marked_dir.joinpath("stack", "colored"),
            self.save_marked_dir.joinpath("_MULTI_"),
            self.save_marked_dir.joinpath("_MULTI_", "colored"),
        ]:
            if not save_output_dir.exists():
                Path.mkdir(save_output_dir)
                logger.info(f"Created : {save_output_dir}")

        # Image buckets
        for save_output_dir in [
            self.manual_dir,
            self.multi_marked_dir,
            self.errors_dir,
        ]:
            if not save_output_dir.exists():
                logger.info(f"Created : {save_output_dir}")
                Path.mkdir(save_output_dir, parents=True)
                Path.mkdir(save_output_dir.joinpath("colored"))

        # Non-image directories
        for save_output_dir in [
            self.results_dir,
            self.image_metrics_dir,
            self.evaluations_dir,
            self.pdf_pages_dir,
        ]:
            if not save_output_dir.exists():
                logger.info(f"Created : {save_output_dir}")
                Path.mkdir(save_output_dir, parents=True)
