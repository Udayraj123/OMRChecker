# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import cv2
import numpy as np
from rich.table import Table
from shapely import get_parts
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge

from src.processors.constants import EDGE_TYPES_IN_ORDER
from src.processors.exceptions import SheetDetectionError
from src.utils.logger import console, logger
from src.utils.math import MathUtils


def rectify(
    edge_contours_map: dict[str, list[tuple[int, int]]],
) -> np.ndarray:
    segments = {
        edge_type.lower(): LineString(edge_contours_map[edge_type])
        for edge_type in EDGE_TYPES_IN_ORDER
    }

    output_shape = _get_output_shape_for_segments(edge_contours_map)

    return _create_backward_output_map(segments, output_shape)


def _get_output_shape_for_segments(
    edge_contours_map: dict[str, list[tuple[int, int]]],
    # enable_cropping: bool,
) -> tuple[int, int]:
    max_width = max(
        MathUtils.distance(edge_contours_map[name][0], edge_contours_map[name][-1])
        for name in ["TOP", "BOTTOM"]
    )
    max_height = max(
        MathUtils.distance(edge_contours_map[name][0], edge_contours_map[name][-1])
        for name in ["LEFT", "RIGHT"]
    )
    return int(max_height), int(max_width)


def transform_line(line, transform_matrix):
    line_points = np.array(line.coords).reshape(-1, 1, 2)
    line_points = cv2.perspectiveTransform(line_points, transform_matrix).squeeze()
    return LineString(line_points)


def merge_page_outline(segments: dict[str, LineString]) -> Polygon:
    merged_segments = linemerge(segments.values())
    if not isinstance(merged_segments, LineString):
        msg = "Page edges do not join into a single closed outline"
        raise SheetDetectionError(
            msg,
            stage="preprocess.geometry",
            code="INVALID_PAGE_OUTLINE",
            suggested_actions=[
                "Set outputs.show_image_level to 4 to inspect detected page edges",
                "Adjust the marker scanZone margins so all page edges are visible",
            ],
        )
    return Polygon(merged_segments)


def _create_backward_output_map(
    segments: dict[str, LineString],
    output_shape: tuple[int, int],
) -> np.ndarray:
    resolution_h, resolution_w = output_shape
    transformed_backward_points_map = np.zeros((resolution_h, resolution_w, 2))

    # TODO: support for in-place transforms when enable_cropping is False
    # map geometric objects to normalized space
    corner_mapping = {
        (0, 0): segments["top"].coords[0],
        (resolution_w, 0): segments["top"].coords[-1],
        (0, resolution_h): segments["bottom"].coords[-1],  # Clockwise order of points
        (resolution_w, resolution_h): segments["bottom"].coords[0],
    }
    # Get page corners tranform matrix
    dst = np.array(list(corner_mapping.keys())).astype("float32")
    src = np.array(list(corner_mapping.values())).astype("float32")
    print_points_mapping_table("Corners Transform", src, dst)

    # TODO: can get this matrix from homography as well! (for inplace alignment)
    transform_matrix = cv2.getPerspectiveTransform(src=src, dst=dst)

    transformed_segments = {
        name: transform_line(segments[name], transform_matrix) for name in segments
    }

    page_outline = merge_page_outline(segments)

    # Reshape to match with perspectiveTransform() expected input
    # (x, 2) -> (x, 1, 2)
    outline_points = np.array(page_outline.exterior.coords)
    outline_points_for_transform = outline_points.reshape(-1, 1, 2)
    transformed_outline_points = cv2.perspectiveTransform(
        outline_points_for_transform, transform_matrix
    ).squeeze()

    transformed_outline = Polygon(transformed_outline_points)
    (
        cropped_page_min_x,
        cropped_page_min_y,
        cropped_page_max_x,
        cropped_page_max_y,
    ) = transformed_outline.buffer(1).bounds

    control_points = [[int(point[0]), int(point[1])] for point in outline_points]
    destination_points = [
        [int(point[0]), int(point[1])] for point in transformed_outline_points
    ]
    print_points_mapping_table(
        "Contours Approx Transform", control_points, destination_points
    )

    logger.debug(
        f"Approx Transformed Bounds: ({cropped_page_min_x:.2f},{cropped_page_min_y:.2f}) -> ({cropped_page_max_x:.2f},{cropped_page_max_y:.2f})",
    )

    transformed_box_with_vertical_curves = MultiLineString(
        [transformed_segments["left"], transformed_segments["right"]]
    )

    # TODO: >> see if RegularGridInterpolator can be used for making this efficient!
    grid_step_points_h = list(range(resolution_h))  # np.linspace(0, 1, resolution_h)
    border_coord_indices = {0: 0, resolution_h - 1: -1}

    # calculate y - values by interpolating x values
    for y_grid_index, grid_step_point in enumerate(grid_step_points_h):
        if y_grid_index in border_coord_indices:
            coord_index = border_coord_indices[y_grid_index]
            intersections = [
                # Clockwise order adjustment
                Point(
                    transformed_segments["left"].coords[-1 if coord_index == 0 else 0]
                ),
                Point(transformed_segments["right"].coords[coord_index]),
            ]
        else:
            horizontal_scan_line = LineString(
                [
                    (cropped_page_min_x, grid_step_point),
                    (cropped_page_max_x, grid_step_point),
                ]
            )
            intersections = list(
                get_parts(
                    transformed_box_with_vertical_curves.intersection(
                        horizontal_scan_line
                    )
                )
            )

        if len(intersections) > 2:
            # TODO: later: here we can find non-corner anchor points to align too!
            logger.warning(grid_step_point, intersections)

        intersections = [
            min(intersections, key=lambda p: p.x),
            max(intersections, key=lambda p: p.x),
        ]

        # TODO: maybe do this using perspectiveTransform on the whole line-strip (based on resolution?
        # TODO: optimization - O(h) -> O(len(contour)) can do per boundary point in a y-sorted fashion

        # TODO: support for maxDisplacements/max_displacements (dx, dy) and check (resolution_w - intersections[1].x) < dx and

        # stretching 'x' intersections to the resolution grid size
        stretched_x_line = np.linspace(
            intersections[0].x, intersections[1].x, resolution_w
        )
        transformed_backward_points_map[y_grid_index, 0:resolution_w, 0] = (
            stretched_x_line
        )

    transformed_box_with_horizontal_curves = MultiLineString(
        [transformed_segments["top"], transformed_segments["bottom"]]
    )
    grid_step_points_w = list(range(resolution_w))  # np.linspace(0, 1, resolution_w)
    border_coord_indices = {0: 0, resolution_w - 1: -1}
    # calculate x - values by interpolating y values
    for x_grid_index, grid_step_point in enumerate(grid_step_points_w):
        if x_grid_index in border_coord_indices:
            coord_index = border_coord_indices[x_grid_index]
            intersections = [
                Point(transformed_segments["top"].coords[coord_index]),
                # Clockwise order adjustment
                Point(
                    transformed_segments["bottom"].coords[-1 if coord_index == 0 else 0]
                ),
            ]
        else:
            vertical_scan_line = LineString(
                [
                    (grid_step_point, cropped_page_min_y),
                    (grid_step_point, cropped_page_max_y),
                ]
            )
            intersections = list(
                get_parts(
                    transformed_box_with_horizontal_curves.intersection(
                        vertical_scan_line
                    )
                )
            )

        # if len(intersections) > 2:
        intersections = [
            min(intersections, key=lambda p: p.y),
            max(intersections, key=lambda p: p.y),
        ]

        # stretching 'y' intersections to the resolution grid size
        stretched_y_line = np.linspace(
            intersections[0].y, intersections[1].y, resolution_h
        )
        transformed_backward_points_map[0:resolution_h, x_grid_index, 1] = (
            stretched_y_line
        )

    # transform grid back to original space
    # (resolution_h, resolution_w, 2) -> (resolution_h * resolution_w, 2)
    backward_map_points = transformed_backward_points_map.reshape(-1, 1, 2)
    # The values represent curve's points
    original_space_points = cv2.perspectiveTransform(
        backward_map_points,
        np.linalg.inv(np.asarray(transform_matrix, dtype=np.float64)),
    ).squeeze()
    #  (resolution_h * resolution_w, 2) -> (resolution_h, resolution_w, 2)
    backward_points_map = original_space_points.reshape(resolution_h, resolution_w, 2)

    # flip x and y coordinate: first y, then x
    return backward_points_map.astype(np.float32)


def print_points_mapping_table(title, control_points, destination_points) -> None:
    table = Table(
        title=title,
        show_header=True,
        show_lines=False,
    )
    table.add_column("Control", style="cyan", no_wrap=True)
    table.add_column("Destination", style="magenta")
    for control_point, destination_point in zip(
        control_points, destination_points, strict=False
    ):
        table.add_row(str(control_point), str(destination_point))
    console.print(table, justify="center")
