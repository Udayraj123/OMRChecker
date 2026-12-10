# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Point selection for one line zone in CropOnDotLines: the chosen edge, its direction, and the destination arc.

Port scope: pure geometry. The caller picks the selected edge from its edge map and resolves the selector name
and the scan-zone options.
"""

from dataclasses import dataclass

from src.algorithm.template.layout.layout_geometry import LayoutPoint  # noqa: TC001
from src.utils.contour_arc import destinations_for_contour
from src.utils.image_ops import reversed_points


def selected_edge_for_line(zone_preset: str, selector: str) -> str:
    # Inner and outer edges of each line zone, as CropOnDotLines has always selected them.
    _check_line_selector(selector)
    if zone_preset == "topLine":
        return "BOTTOM" if selector == "LINE_INNER_EDGE" else "TOP"
    if zone_preset == "leftLine":
        return "RIGHT" if selector == "LINE_INNER_EDGE" else "LEFT"
    if zone_preset == "bottomLine":
        return "TOP" if selector == "LINE_INNER_EDGE" else "BOTTOM"
    if zone_preset == "rightLine":
        return "LEFT" if selector == "LINE_INNER_EDGE" else "RIGHT"
    msg = f"Unknown line zone: {zone_preset}"
    raise ValueError(msg)


def target_edge_for_line(zone_preset: str) -> str:
    # The page edge a line zone sits on; its contour is reversed to match this edge.
    if zone_preset == "topLine":
        return "TOP"
    if zone_preset == "leftLine":
        return "LEFT"
    if zone_preset == "bottomLine":
        return "BOTTOM"
    if zone_preset == "rightLine":
        return "RIGHT"
    msg = f"Unknown line zone: {zone_preset}"
    raise ValueError(msg)


def _check_line_selector(selector: str) -> None:
    # Two comparisons, not `in`: python2ts disables `in` (it swaps the operands).
    if selector != "LINE_INNER_EDGE" and selector != "LINE_OUTER_EDGE":  # noqa: PLR1714
        msg = f"Unknown line selector: {selector}"
        raise ValueError(msg)


@dataclass(frozen=True)
class LinePoints:
    control_points: list[LayoutPoint]
    destination_points: list[LayoutPoint]
    selected_contour: list[LayoutPoint]


def select_line_points(  # noqa: PLR0913 - one argument per step input; a dataclass would need a class in port scope
    selected_contour: list[LayoutPoint],
    selected_edge: str,
    target_edge: str,
    line_start: LayoutPoint,
    line_end: LayoutPoint,
    max_points: int,
) -> LinePoints:
    # Clockwise order: the contour and the destination line are reversed together, or neither is.
    oriented_contour = (
        reversed_points(selected_contour)
        if selected_edge != target_edge
        else selected_contour
    )
    start = line_end if selected_edge != target_edge else line_start
    end = line_start if selected_edge != target_edge else line_end
    destination_points = destinations_for_contour(
        oriented_contour, start, end, max_points
    )
    return LinePoints(oriented_contour, destination_points, oriented_contour)
