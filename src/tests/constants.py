# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

FROZEN_TIMESTAMP = "1970-01-01 00:00:00+00:00"
CURRENT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = CURRENT_DIR.parents[1] / "samples"
IMAGE_SNAPSHOTS_PATH = CURRENT_DIR.joinpath("__image_snapshots__")

RESULTS_CSV_PATH = Path("Results", "Results_12AM.csv")
MULTIMARKED_CSV_PATH = Path("Manual", "MultiMarkedFiles.csv")
ERRORS_CSV_PATH = Path("Manual", "ErrorFiles.csv")
