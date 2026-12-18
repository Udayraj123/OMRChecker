# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.processors.crop_page_options import (
    DEFAULT_CROP_PAGE_OPTIONS,
    CropPageOptions,
    closes_morph_kernel,
    resolve_crop_page_options,
)


def test_defaults_match_python_crop_page_defaults() -> None:
    assert (
        CropPageOptions(
            morph_kernel=[10, 10],
            use_colored_canny=False,
            should_fail_if_page_not_found=True,
        )
        == DEFAULT_CROP_PAGE_OPTIONS
    )


def test_resolve_keeps_defaults_for_missing_keys() -> None:
    assert resolve_crop_page_options({}) == DEFAULT_CROP_PAGE_OPTIONS


def test_resolve_reads_each_option() -> None:
    resolved = resolve_crop_page_options(
        {
            "morphKernel": [15, 15],
            "useColoredCanny": True,
            "shouldFailIfPageNotFound": False,
        }
    )
    assert resolved.morph_kernel == [15, 15]
    assert resolved.use_colored_canny is True
    assert resolved.should_fail_if_page_not_found is False


def test_closing_runs_only_when_kernel_is_wider_than_one() -> None:
    assert closes_morph_kernel([10, 10]) is True
    assert closes_morph_kernel([1, 1]) is False
