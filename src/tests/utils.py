# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
import os
import shutil
from contextlib import chdir
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from freezegun import freeze_time

from main import entry_point_for_args
from src.tests.constants import FROZEN_TIMESTAMP, IMAGE_SNAPSHOTS_PATH
from src.utils.file import PathUtils

if TYPE_CHECKING:
    from collections.abc import Callable


def setup_mocker_patches(mocker) -> None:
    mock_imshow = mocker.patch("cv2.imshow")
    mock_imshow.return_value = True

    mock_destroy_all_windows = mocker.patch("cv2.destroyAllWindows")
    mock_destroy_all_windows.return_value = True

    mock_wait_key = mocker.patch("cv2.waitKey")
    mock_wait_key.return_value = ord("q")


def run_entry_point(input_path, output_dir) -> None:
    args = {
        "debug": True,
        "input_paths": [input_path],
        "output_dir": output_dir,
        "setLayout": False,
        "outputMode": "default",
    }

    with freeze_time(FROZEN_TIMESTAMP, tz_offset=timedelta(hours=0, minutes=0)):
        os.environ["TZ"] = "UTC"
        import time  # noqa: PLC0415

        time.tzset()
        frozen_localtime = time.localtime()
        assert frozen_localtime.tm_hour == 0, (
            f"Frozen localtime is not 0: got {frozen_localtime.tm_hour}"
        )
        entry_point_for_args(args)


def write_modified(modify_content, boilerplate, sample_json_path) -> None:
    if boilerplate is None:
        return

    content = deepcopy(boilerplate)

    if modify_content is not None:
        returned_value = modify_content(content)
        if returned_value is not None:
            content = returned_value

    with Path.open(sample_json_path, "w") as f:
        json.dump(content, f)


def generate_write_jsons_and_run(
    sample_path: Path,
    template_boilerplate=None,
    config_boilerplate=None,
    evaluation_boilerplate=None,
) -> Callable[..., Path]:
    if (template_boilerplate or config_boilerplate or evaluation_boilerplate) is None:
        msg = "No boilerplates found. Provide atleast one boilerplate to write json."
        raise ValueError(msg)

    def write_jsons_and_run(
        mocker,
        work_dir: Path,
        modify_template=None,
        modify_config=None,
        modify_evaluation=None,
    ) -> Path:
        input_dir = work_dir / sample_path.name
        shutil.copytree(
            sample_path, input_dir, ignore=shutil.ignore_patterns("*.py", "__pycache__")
        )
        write_modified(
            modify_template, template_boilerplate, input_dir / "template.json"
        )
        write_modified(modify_config, config_boilerplate, input_dir / "config.json")
        write_modified(
            modify_evaluation, evaluation_boilerplate, input_dir / "evaluation.json"
        )
        setup_mocker_patches(mocker)
        # Relative paths keep the CSV path columns independent of the temp directory
        with chdir(work_dir):
            run_entry_point(Path(input_dir.name), Path("outputs"))
        mocker.resetall()
        return work_dir / "outputs"

    return write_jsons_and_run


def extract_all_csv_outputs(output_dir) -> dict[str, str]:
    sample_outputs = {}
    for _dir, _subdir, _files in os.walk(output_dir):
        for file in Path(_dir).glob("*.csv"):
            output_df = extract_output_data(file)
            relative_path = PathUtils.convert_to_posix_path(
                os.path.relpath(file, output_dir)
            )
            # pandas pads some rows with trailing spaces depending on version.
            sample_outputs[relative_path] = "\n".join(
                line.rstrip() for line in output_df.to_string().splitlines()
            )
    return sample_outputs


def extract_output_data(path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def assert_image_snapshot(output_dir, image_path, image_snapshot) -> None:
    output_path = str(Path(output_dir, image_path))
    # Note: image snapshots are updated using the --image-snapshot-update flag
    image_snapshot(output_path, IMAGE_SNAPSHOTS_PATH.joinpath(image_path))
