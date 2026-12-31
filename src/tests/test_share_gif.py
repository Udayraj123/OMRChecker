# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.utils.share_gif import (
    create_share_gif_from_checked_dir,
    sample_image_paths,
)


def test_sample_image_paths_even_stride() -> None:
    paths = [Path(f"{index}.jpg") for index in range(10)]
    sampled = sample_image_paths(paths, 4)
    assert len(sampled) == 4
    assert sampled[0] == paths[0]
    assert sampled[-1] == paths[-1]


def test_create_share_gif_writes_file(tmp_path: Path) -> None:
    checked = tmp_path / "CheckedOMRs"
    checked.mkdir()
    for index in range(5):
        image = np.full((60, 80), 200 - index * 10, dtype=np.uint8)
        cv2.imwrite(str(checked / f"sheet-{index}.jpg"), image)

    output = tmp_path / "share.gif"
    written = create_share_gif_from_checked_dir(
        checked,
        output,
        {
            "enabled": True,
            "sample_count": 3,
            "max_width": 80,
            "duration_ms": 100,
            "end_card_count": 2,
        },
        {
            "enabled": True,
            "text": "Processed using OMRChecker",
            "position": "center",
            "opacity": 0.9,
        },
    )
    assert written == output
    assert output.is_file()
    assert output.stat().st_size > 0


def test_create_share_gif_disabled(tmp_path: Path) -> None:
    assert (
        create_share_gif_from_checked_dir(
            tmp_path, tmp_path / "share.gif", {"enabled": False}, None
        )
        is None
    )


def test_end_cards_skipped_when_watermark_disabled(tmp_path: Path) -> None:
    checked = tmp_path / "CheckedOMRs"
    checked.mkdir()
    cv2.imwrite(str(checked / "a.jpg"), np.full((40, 60), 200, dtype=np.uint8))
    output = tmp_path / "share.gif"
    create_share_gif_from_checked_dir(
        checked,
        output,
        {
            "enabled": True,
            "sample_count": 1,
            "max_width": 60,
            "duration_ms": 100,
            "end_card_count": 5,
        },
        {"enabled": False, "text": "X"},
    )
    with Image.open(output) as gif:
        frame_count = 0
        while True:
            frame_count += 1
            try:
                gif.seek(frame_count)
            except EOFError:
                break
        assert frame_count == 1
