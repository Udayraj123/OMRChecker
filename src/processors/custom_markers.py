# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure template-marker matching for CropOnCustomMarkers. Each scale keeps the first strictly
# better score, and the first argmax in row-major order wins (as np.argwhere()[0] does).
from dataclasses import dataclass

import cv2
from cv2.typing import MatLike  # noqa: TC002

from src.algorithm.template.layout.layout_geometry import compute_marker_scales
from src.utils.checked_access import require_index


@dataclass(frozen=True)
class MarkerMatch:
    x: int
    y: int
    width: int
    height: int
    scale: float
    score: float


def best_marker_match(
    patch: MatLike, marker: MatLike, rescale_low: float, rescale_high: float, steps: int
) -> MarkerMatch | None:
    marker_height = marker.shape[0]
    marker_width = marker.shape[1]
    patch_height = patch.shape[0]
    patch_width = patch.shape[1]
    fitting_matches: list[MarkerMatch] = []
    for scale in compute_marker_scales(rescale_low, rescale_high, steps):
        rescaled = cv2.resize(
            marker, [int(marker_width * scale), int(marker_height * scale)]
        )
        rescaled_height = rescaled.shape[0]
        rescaled_width = rescaled.shape[1]
        if rescaled_height > patch_height or rescaled_width > patch_width:
            continue
        result = cv2.matchTemplate(patch, rescaled, cv2.TM_CCOEFF_NORMED)
        _min_value, max_value, _min_location, max_location = cv2.minMaxLoc(result)
        fitting_matches.append(
            MarkerMatch(
                require_index(max_location, 0),
                require_index(max_location, 1),
                rescaled_width,
                rescaled_height,
                scale,
                max_value,
            )
        )
    # Only a score above zero is a match; max() keeps the first of equal scores.
    scored = [match for match in fitting_matches if match.score > 0.0]
    if len(scored) == 0:
        return None
    return max(scored, key=lambda match: match.score)
