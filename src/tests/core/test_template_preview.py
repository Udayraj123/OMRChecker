# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import numpy as np

from main import entry_point_for_args
from src.core.template_preview import draw_template_preview, load_template

SAMPLE_DIR = Path("samples/2-omr-marker/ScanBatch1")
TEMPLATE_DIR = Path("samples/2-omr-marker")


def test_set_layout_mode_shows_the_editor_preview(tmp_path, mocker) -> None:
    show_for_roi = mocker.patch("src.entry.InteractionUtils.show_for_roi")

    entry_point_for_args(
        {
            "debug": False,
            "input_paths": [str(TEMPLATE_DIR)],
            "output_dir": str(tmp_path),
            "setLayout": True,
            "outputMode": "default",
        }
    )

    shown_images = dict(call.args for call in show_for_roi.call_args_list)
    assert sorted(shown_images) == [
        "Template Layout: camscanner-1.jpg",
        "Template Layout: camscanner-2.jpg",
    ]
    shown_image = shown_images["Template Layout: camscanner-1.jpg"]
    expected = draw_template_preview(
        load_template(TEMPLATE_DIR / "template.json", TEMPLATE_DIR / "config.json"),
        SAMPLE_DIR / "camscanner-1.jpg",
    )
    assert np.array_equal(shown_image, expected)
    assert shown_image.shape[:2] == (1500, 1846)
