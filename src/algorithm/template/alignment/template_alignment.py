# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

from src.algorithm.template.alignment.block_shift_estimator import (
    apply_template_alignment_with_estimator,
    estimator_requires_sift,
    resolve_block_shift_estimator,
)
from src.utils.runtime_profile import require_capability

if TYPE_CHECKING:
    from src.algorithm.template.template import Template


# TODO: move into template class
def apply_template_alignment(gray_image, colored_image, template: Template, config):
    estimator = resolve_block_shift_estimator(template)
    if estimator_requires_sift(estimator):
        require_capability("supports_sift_alignment", feature="SIFT template alignment")
    return apply_template_alignment_with_estimator(
        gray_image,
        colored_image,
        template,
        config,
        estimator=estimator,
    )
