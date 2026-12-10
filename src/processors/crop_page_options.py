# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure option resolution for CropPage. No cv2 here, so python2ts can translate it (see
# AGENTS.md, Python to TypeScript porting).
from dataclasses import dataclass

from src.utils.checked_access import require_index


@dataclass(frozen=True)
class CropPageOptions:
    morph_kernel: list[int]
    use_colored_canny: bool
    # False: return the input unchanged when the page edge is missing.
    should_fail_if_page_not_found: bool


DEFAULT_CROP_PAGE_OPTIONS = CropPageOptions([10, 10], False, True)  # noqa: FBT003 - positional for the generator


# Positional construction: python2ts maps keyword arguments to an object, not to the
# generated constructor's parameters.
def resolve_crop_page_options(options: dict) -> CropPageOptions:
    return CropPageOptions(
        options.get("morphKernel", DEFAULT_CROP_PAGE_OPTIONS.morph_kernel),
        options.get("useColoredCanny", DEFAULT_CROP_PAGE_OPTIONS.use_colored_canny),
        options.get(
            "shouldFailIfPageNotFound",
            DEFAULT_CROP_PAGE_OPTIONS.should_fail_if_page_not_found,
        ),
    )


# Closing the holes in the edge map is skipped for a kernel that is 1 wide.
def closes_morph_kernel(morph_kernel: list[int]) -> bool:
    return require_index(morph_kernel, 0) > 1
