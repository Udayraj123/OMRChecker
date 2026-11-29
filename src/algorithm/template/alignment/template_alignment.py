# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING

from src.algorithm.template.alignment.k_nearest_interpolation import (
    apply_k_nearest_interpolation_inplace,
)
from src.utils.image import ImageUtils
from src.utils.logger import logger
from src.utils.runtime_profile import require_capability

if TYPE_CHECKING:
    from src.algorithm.template.template import Template


# TODO: move into template class
def apply_template_alignment(gray_image, colored_image, template: Template, config):
    require_capability("supports_sift_alignment", feature="SIFT template alignment")
    # Parsed
    template_margins, template_max_displacement = (
        template.alignment["margins"],
        template.alignment["maxDisplacement"],
    )

    # Pre-processed
    gray_alignment_image, colored_alignment_image = (
        template.alignment["gray_alignment_image"],
        template.alignment["colored_alignment_image"],
    )

    # Note: resize also creates a copy
    (
        gray_image,
        colored_image,
        gray_alignment_image,
        colored_alignment_image,
    ) = ImageUtils.resize_to_dimensions(
        template.template_dimensions,
        gray_image,
        colored_image,
        gray_alignment_image,
        colored_alignment_image,
    )

    # TODO: wrap this loop body into a function and generalize into passing *any* scanZone in this.
    for field_block in template.field_blocks:
        field_block_name = field_block.name
        field_block.shifts = [0, 0]
        bounding_box_origin = field_block.bounding_box_origin
        bounding_box_dimensions = field_block.bounding_box_dimensions
        field_block_alignment = field_block.alignment

        margins = field_block_alignment.get("margins", template_margins)
        max_displacement = field_block_alignment.get(
            "maxDisplacement", template_max_displacement
        )

        if max_displacement == 0:
            # Skip alignment computation for this field block if allowed displacement is zero
            continue

        # compute zone and clip to image dimensions
        zone_start = [
            int(bounding_box_origin[0] - margins["left"]),
            int(bounding_box_origin[1] - margins["top"]),
        ]
        zone_end = [
            int(bounding_box_origin[0] + margins["right"] + bounding_box_dimensions[0]),
            int(
                bounding_box_origin[1] + margins["bottom"] + bounding_box_dimensions[1]
            ),
        ]
        logger.debug(
            field_block.name,
            field_block.to_json(),
            gray_image.shape,
            gray_alignment_image.shape,
            zone_start,
            zone_end,
        )
        block_gray_image, _block_colored_image, block_gray_alignment_image = (
            (
                None
                if image is None
                else image[zone_start[1] : zone_end[1], zone_start[0] : zone_end[0]]
            )
            for image in [gray_image, colored_image, gray_alignment_image]
        )

        # Shifts template bubble coordinates; the image itself is not warped
        average_shifts = apply_k_nearest_interpolation_inplace(
            field_block,
            block_gray_image,
            block_gray_alignment_image,
            max_displacement,
            margins,
            config,
        )

        logger.debug(
            "field_block",
            field_block_name,
            bounding_box_origin,
            bounding_box_dimensions,
            average_shifts,
        )

    return gray_image, colored_image, template
