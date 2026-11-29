# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
from dotmap import DotMap

from src.utils.debug_images import DebugImages, DebugLevel
from src.utils.interaction import InteractionUtils


def build_debug_images(show_image_level=0, save_image_level=0) -> DebugImages:
    return DebugImages(
        DotMap(
            {
                "outputs": {
                    "show_image_level": show_image_level,
                    "save_image_level": save_image_level,
                }
            }
        )
    )


@pytest.fixture
def shown_titles(monkeypatch):
    titles = []
    monkeypatch.setattr(
        InteractionUtils, "show", lambda title, *_args, **_kwargs: titles.append(title)
    )
    return titles


def test_failures_show_from_results_level(shown_titles):
    debug_images = build_debug_images(show_image_level=DebugLevel.RESULTS)
    image = np.zeros((2, 2), dtype=np.uint8)

    debug_images.show_image(DebugLevel.STEPS, "step", image)
    debug_images.show_image(DebugLevel.STEPS, "failed step", image, on_failure=True)

    assert shown_titles == ["failed step"]


def test_failures_hidden_when_showing_is_off(shown_titles):
    debug_images = build_debug_images(show_image_level=0)

    debug_images.show_image(
        DebugLevel.STEPS, "failed step", np.zeros((2, 2)), on_failure=True
    )

    assert shown_titles == []


def test_collect_only_below_show_level():
    debug_images = build_debug_images(show_image_level=DebugLevel.STEPS)
    image = np.zeros((2, 2), dtype=np.uint8)

    debug_images.collect_images(DebugLevel.INTERMEDIATES, image)
    assert debug_images.collected_images == []

    debug_images.collect_images(DebugLevel.STEPS, image, image)
    assert len(debug_images.collected_images) == 2

    debug_images.clear_collected()
    assert debug_images.collected_images == []


def test_save_image_skips_levels_above_save_level():
    debug_images = build_debug_images(save_image_level=DebugLevel.ALIGNMENT)
    image = np.zeros((2, 2), dtype=np.uint8)

    debug_images.append_save_image("resized", range(3, 7), image)
    debug_images.append_save_image("aligned", [1, 2, 3], image)

    assert dict(debug_images.gray_images).keys() == {1, 2}
    assert debug_images.gray_images[1][0][0] == "aligned"


def test_saved_image_is_a_copy():
    debug_images = build_debug_images(save_image_level=DebugLevel.RESULTS)
    image = np.zeros((2, 2), dtype=np.uint8)

    debug_images.append_save_image("result", 1, image)
    image[0, 0] = 255

    assert debug_images.gray_images[1][0][1][0, 0] == 0
