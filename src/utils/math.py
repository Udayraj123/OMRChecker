# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT


import numpy as np
from matplotlib import colors

from src.algorithm.template.layout.layout_geometry import (
    LayoutPoint,
)
from src.utils import rectangle_points
from src.utils.corner_geometry import (
    MAX_CORNER_COSINE,
    compute_point_distance,
    order_corner_indices,
)


class MathUtils:
    """A Static-only Class to hold common math utilities & wrappers for easy integration with OpenCV and OMRChecker."""

    @staticmethod
    def distance(point1, point2):
        return compute_point_distance(
            LayoutPoint(float(point1[0]), float(point1[1])),
            LayoutPoint(float(point2[0]), float(point2[1])),
        )

    @staticmethod
    def shift_points_from_origin(new_origin, list_of_points):
        return rectangle_points.shift_points_from_origin(new_origin, list_of_points)

    @staticmethod
    def add_points(new_origin, point):
        return rectangle_points.add_points(new_origin, point)

    @staticmethod
    def subtract_points(point, new_origin):
        return [
            point[0] - new_origin[0],
            point[1] - new_origin[1],
        ]

    @staticmethod
    def shift_points_to_origin(new_origin, list_of_points):
        return [
            MathUtils.subtract_points(point, new_origin) for point in list_of_points
        ]

    @staticmethod
    def get_point_on_line_by_ratio(edge_line, length_ratio):
        start, end = edge_line
        return [
            start[0] + (end[0] - start[0]) * length_ratio,
            start[1] + (end[1] - start[1]) * length_ratio,
        ]

    @staticmethod
    def order_four_points(points, dtype="int"):
        points = np.array(points, dtype=dtype)
        indices = order_corner_indices(
            [LayoutPoint(float(x), float(y)) for x, y in points.tolist()]
        )
        ordered_indices = [
            indices.top_left,
            indices.top_right,
            indices.bottom_right,
            indices.bottom_left,
        ]
        rect = points[ordered_indices]
        # returns the ordered coordinates (tl, tr, br, bl)
        return rect, ordered_indices

    @staticmethod
    def get_tuple_points(points):
        return [(int(point[0]), int(point[1])) for point in points]

    @staticmethod
    def get_bounding_box_of_points(points):
        min_x, min_y = np.min(points, axis=0)
        max_x, max_y = np.max(points, axis=0)
        # returns the ordered coordinates (tl, tr, br, bl)
        bounding_box = np.array(
            [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
        )
        box_dimensions = (int(max_x - min_x), int(max_y - min_y))
        return bounding_box, box_dimensions

    @staticmethod
    def get_rectangle_points_from_box(origin, dimensions):
        return rectangle_points.get_rectangle_points_from_box(origin, dimensions)

    @staticmethod
    def get_rectangle_points(x, y, w, h):
        return rectangle_points.get_rectangle_points(x, y, w, h)

    @staticmethod
    def select_edge_from_rectangle(rectangle, edge_type):
        return rectangle_points.select_edge_from_rectangle(rectangle, edge_type)

    MAX_COSINE = MAX_CORNER_COSINE

    @staticmethod
    def check_collinear_points(point1, point2, point3):
        (
            [x1, y1],
            [x2, y2],
            [x3, y3],
        ) = (
            point1,
            point2,
            point3,
        )
        return (y1 - y2) * (x1 - x3) == (y1 - y3) * (x1 - x2)

    @staticmethod
    def convert_to_bgr(any_color):
        r, g, b = tuple(int(x * 255) for x in colors.to_rgb(any_color))
        return (b, g, r)

    @staticmethod
    def chunks(input_list, chunk_size):
        chunk_size = max(1, chunk_size)
        return (
            input_list[i : i + chunk_size]
            for i in range(0, len(input_list), chunk_size)
        )
