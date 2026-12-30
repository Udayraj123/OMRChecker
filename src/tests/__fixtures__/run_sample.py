# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from contextlib import chdir
from pathlib import Path
from typing import TYPE_CHECKING

from src.tests.constants import SAMPLES_DIR
from src.tests.utils import (
    extract_all_csv_outputs,
    run_entry_point,
    setup_mocker_patches,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def run_sample_fixture(tmp_path: Path) -> Callable[..., tuple[dict[str, str], Path]]:
    def run_sample(mocker, sample_path) -> tuple[dict[str, str], Path]:
        setup_mocker_patches(mocker)
        # Relative paths keep the CSV path columns independent of the temp directory
        (tmp_path / "samples").symlink_to(SAMPLES_DIR)
        output_dir = Path("outputs", sample_path)
        with chdir(tmp_path):
            run_entry_point(Path("samples", sample_path), output_dir)
            sample_outputs = extract_all_csv_outputs(output_dir)
        mocker.resetall()
        return sample_outputs, tmp_path / output_dir

    return run_sample
