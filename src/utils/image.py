# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from collections.abc import Sequence
from pathlib import Path
from typing import Any, overload

import cv2
import numpy as np
import pymupdf
from cv2.typing import MatLike
from dotmap import DotMap
from matplotlib import pyplot as plt
from shapely import LineString, Point

from src.processors.constants import EDGE_TYPES_IN_ORDER, EdgeType
from src.utils.checksum import print_file_checksum
from src.utils.constants import CLR_WHITE
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger
from src.utils.math import MathUtils

plt.rcParams["figure.figsize"] = (10.0, 8.0)

CLAHE_HELPER = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))


class ImageReadError(OSError):
    """OpenCV could not decode the image file."""


class ImageUtils:
    """A Static-only Class to hold common image processing utilities & wrappers over OpenCV functions."""

    @staticmethod
    def read_image_util(file_path: Path, tuning_config: DotMap):
        print_file_checksum(file_path, "md5")
        encoded_path = str(file_path)
        if tuning_config.outputs.colored_outputs_enabled:
            colored_image = cv2.imread(encoded_path, cv2.IMREAD_COLOR)
            if colored_image is None:
                msg = f"Unable to read image: {file_path}"
                raise ImageReadError(msg)
            gray_image = cv2.cvtColor(colored_image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = cv2.imread(encoded_path, cv2.IMREAD_GRAYSCALE)
            if gray_image is None:
                msg = f"Unable to read image: {file_path}"
                raise ImageReadError(msg)
            colored_image = None

        return gray_image, colored_image

    @staticmethod
    def resolve_pdf_pages(page_spec: object, doc_len: int) -> list[int]:
        """Resolve a 1-based page spec into page numbers (deduped, order kept)."""
        if page_spec is None:
            return list(range(1, doc_len + 1))
        if isinstance(page_spec, int):
            return [page_spec]
        if isinstance(page_spec, str):
            if "-" in page_spec:
                start_text, end_text = page_spec.split("-", 1)
                start = int(start_text) if start_text else 1
                end = int(end_text) if end_text else doc_len
                return list(range(start, end + 1))
            return [int(page_spec)]
        if isinstance(page_spec, list):
            result: list[int] = []
            seen: set[int] = set()
            for item in page_spec:
                for page in ImageUtils.resolve_pdf_pages(item, doc_len):
                    if page in seen:
                        continue
                    seen.add(page)
                    result.append(page)
            return result
        return []

    @staticmethod
    def detect_pdf_native_dpi(doc: pymupdf.Document, pages: Sequence[int]) -> int:
        """DPI from embedded images vs page size in points; falls back to 72."""
        dpis: list[int] = []
        for page_index in pages:
            page = doc[page_index]
            page_width, page_height = page.rect.width, page.rect.height
            for image_info in page.get_images(full=True):
                image_data = doc.extract_image(image_info[0])
                image_width, image_height = image_data["width"], image_data["height"]
                dpi_w = int(image_width * 72 / page_width)
                dpi_h = int(image_height * 72 / page_height)
                dpis.append(max(dpi_w, dpi_h))
        return max(dpis) if dpis else 72

    @staticmethod
    def render_pdf_pages(
        file_path: Path, tuning_config: DotMap, render_dir: Path
    ) -> list[tuple[str, Path]]:
        """Render selected PDF pages to grayscale PNGs under render_dir."""
        try:
            document = pymupdf.open(str(file_path))
        except (OSError, RuntimeError, ValueError) as error:
            msg = f"Failed to open PDF: '{file_path}'"
            raise ImageReadError(msg) from error

        try:
            pdf_params = tuning_config.pdf_params
            page_count = len(document)
            logger.info(
                f"Processing PDF '{file_path.name}' "
                f"(pdf_dpi={pdf_params.pdf_dpi}, pdf_page={pdf_params.pdf_page})"
            )
            user_pages = ImageUtils.resolve_pdf_pages(pdf_params.pdf_page, page_count)
            zero_based_pages: list[int] = []
            for page_number in user_pages:
                if page_number < 1 or page_number > page_count:
                    logger.warning(
                        f"PDF page {page_number} out of range for '{file_path}' "
                        f"(has {page_count} pages), skipping page."
                    )
                    continue
                zero_based_pages.append(page_number - 1)

            if not zero_based_pages:
                msg = f"No valid pages selected for PDF: '{file_path}'"
                raise InputConfigurationError(msg)

            dpi = pdf_params.pdf_dpi
            if dpi == "auto":
                dpi = ImageUtils.detect_pdf_native_dpi(document, zero_based_pages)
                logger.info(f"Auto-detected PDF native DPI: {dpi}")

            render_dir.mkdir(parents=True, exist_ok=True)
            rendered: list[tuple[str, Path]] = []
            for page_index in zero_based_pages:
                page = document[page_index]
                matrix = pymupdf.Matrix(dpi / 72, dpi / 72)
                pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY)
                image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                    pixmap.height, pixmap.width
                )
                display_name = (
                    f"{file_path.stem}_p{page_index + 1}.png"
                    if page_count > 1
                    else f"{file_path.stem}.png"
                )
                output_path = render_dir / display_name
                if not cv2.imwrite(str(output_path), image):
                    msg = f"Failed to write rendered PDF page: '{output_path}'"
                    raise ImageReadError(msg)
                rendered.append((display_name, output_path))
            return rendered
        finally:
            document.close()

    @staticmethod
    def prepare_sheet_images(
        file_path: Path,
        tuning_config: DotMap,
        render_dir: Path,
        existing_image_names: set[str] | None = None,
    ) -> list[Path]:
        """Return raster paths to process; PDFs are rendered into render_dir first."""
        if file_path.suffix.lower() != ".pdf":
            return [file_path]

        rendered = ImageUtils.render_pdf_pages(file_path, tuning_config, render_dir)
        collision_names = existing_image_names or set()
        paths: list[Path] = []
        for display_name, output_path in rendered:
            if display_name in collision_names:
                logger.warning(
                    f"PDF page name '{display_name}' collides with an existing image "
                    "file, output may be overwritten."
                )
            paths.append(output_path)
        return paths

    @staticmethod
    def read_grayscale_reference(path: Path, purpose: str) -> MatLike:
        if not path.exists():
            msg = f"{purpose} not found at {path}"
            raise FileNotFoundError(msg)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            msg = f"Unable to read {purpose} at {path}"
            raise ImageReadError(msg)
        return image

    @staticmethod
    def save_img(path, final_marked) -> None:
        cv2.imwrite(path, final_marked)

    @staticmethod
    def save_marked_image(save_marked_dir, file_id, final_marked) -> None:
        image_path = str(save_marked_dir.joinpath(file_id))
        logger.info(f"Saving Image to '{image_path}'")
        ImageUtils.save_img(image_path, final_marked)

    @overload
    @staticmethod
    def resize_to_shape(image_shape: Sequence[int], image: MatLike, /) -> MatLike: ...
    @overload
    @staticmethod
    def resize_to_shape(
        image_shape: Sequence[int], *images: MatLike | None
    ) -> list[Any]: ...
    @staticmethod
    def resize_to_shape(
        image_shape: Sequence[int], *images: MatLike | None
    ) -> MatLike | list[Any]:
        h, w = image_shape
        return ImageUtils.resize_one_or_many(images, w, h)

    @overload
    @staticmethod
    def resize_to_dimensions(
        image_dimensions: Sequence[int], image: MatLike, /
    ) -> MatLike: ...
    @overload
    @staticmethod
    def resize_to_dimensions(
        image_dimensions: Sequence[int], *images: MatLike | None
    ) -> list[Any]: ...
    @staticmethod
    def resize_to_dimensions(
        image_dimensions: Sequence[int], *images: MatLike | None
    ) -> MatLike | list[Any]:
        w, h = image_dimensions
        return ImageUtils.resize_one_or_many(images, w, h)

    @staticmethod
    def resize_one_or_many(
        images: Sequence[MatLike | None], u_width, u_height
    ) -> MatLike | list[Any]:
        resized = ImageUtils.resize_multiple(images, u_width, u_height)
        return resized[0] if len(resized) == 1 else resized

    @staticmethod
    def resize_multiple(
        images: Sequence[MatLike | None], u_width=None, u_height=None
    ) -> list[Any]:
        return [ImageUtils.resize_single(image, u_width, u_height) for image in images]

    @overload
    @staticmethod
    def resize_single(image: MatLike, u_width=None, u_height=None) -> MatLike: ...
    @overload
    @staticmethod
    def resize_single(image: None, u_width=None, u_height=None) -> None: ...
    @staticmethod
    def resize_single(
        image: MatLike | None, u_width=None, u_height=None
    ) -> MatLike | None:
        if image is None:
            return None
        h, w = image.shape[:2]
        if u_height is None:
            u_height = int(h * u_width / w)
        if u_width is None:
            u_width = int(w * u_height / h)

        if u_height == h and u_width == w:
            # No need to resize
            return image
        return cv2.resize(image, (int(u_width), int(u_height)))

    @staticmethod
    def get_cropped_warped_rectangle_points(ordered_page_corners):
        # Note: This utility would just find a good size ratio for the cropped image to look more realistic
        # but since we're anyway resizing the image, it doesn't make much sense to use these calculations
        (tl, tr, br, bl) = ordered_page_corners

        length_t = MathUtils.distance(tr, tl)
        length_b = MathUtils.distance(br, bl)
        length_r = MathUtils.distance(tr, br)
        length_l = MathUtils.distance(tl, bl)

        # compute the width of the new image, which will be the
        max_width = max(int(length_t), int(length_b))

        # compute the height of the new image, which will be the
        max_height = max(int(length_r), int(length_l))

        # now that we have the dimensions of the new image, construct
        # the set of destination points to obtain a "birds eye view",
        # (i.e. top-down view) of the image

        warped_points = np.array(
            [
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1],
            ],
            dtype="float32",
        )
        warped_box_dimensions = (max_width, max_height)
        return warped_points, warped_box_dimensions

    @staticmethod
    def extract_contours(cnts):
        contours_length_cv2 = 2
        contours_length_cv3 = 3

        # source: imutils package
        # if the length the contours tuple returned by cv2.findContours
        # is '2' then we are using either OpenCV v2.4, v4-beta, or
        # v4-official
        if len(cnts) == contours_length_cv2:
            cnts = cnts[0]

        # if the length of the contours tuple is '3' then we are using
        # either OpenCV v3, v4-pre, or v4-alpha
        elif len(cnts) == contours_length_cv3:
            cnts = cnts[1]

        # otherwise OpenCV has changed their cv2.findContours return
        # signature yet again and I have no idea WTH is going on
        else:
            msg = (
                "Contours tuple must have length 2 or 3, "
                "otherwise OpenCV changed their cv2.findContours return "
                "signature yet again. Refer to OpenCV's documentation "
                f"in that case. provided: {len(cnts)}"
            )
            raise RuntimeError(msg)

        # return the actual contours array
        return cnts

    @staticmethod
    def normalize_single(image, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX):
        if image is None or image.max() == image.min():
            return image

        return cv2.normalize(image, None, alpha, beta, norm_type)  # pyright: ignore[reportCallIssue, reportArgumentType]

    @overload
    @staticmethod
    def normalize(
        image: MatLike, /, *, alpha: int = 0, beta: int = 255, norm_type: int = ...
    ) -> MatLike: ...
    @overload
    @staticmethod
    def normalize(
        *images: MatLike | None, alpha: int = 0, beta: int = 255, norm_type: int = ...
    ) -> list[Any]: ...
    @staticmethod
    def normalize(
        *images: MatLike | None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
    ) -> Any:
        if len(images) == 1:
            return ImageUtils.normalize_single(images[0], alpha, beta, norm_type)
        return [
            ImageUtils.normalize_single(image, alpha, beta, norm_type)
            for image in images
        ]

    @staticmethod
    def adjust_gamma(image, gamma=1.0):
        # build a lookup table mapping the pixel values [0, 255] to
        # their adjusted gamma values
        inv_gamma = 1.0 / gamma
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]
        ).astype("uint8")

        # apply gamma correction using the lookup table
        return cv2.LUT(image, table)

    @staticmethod
    def get_control_destination_points_from_contour(
        source_contour, warped_line, max_points=None
    ):
        total_points = len(source_contour)
        if max_points is None:
            max_points = total_points
        allowed_min_points = 2
        if max_points < allowed_min_points:
            msg = f"max_points={max_points} < {allowed_min_points}"
            raise ValueError(msg)
        start, end = warped_line

        warped_line_length = MathUtils.distance(start, end)
        contour_length = 0
        for i in range(1, total_points):
            contour_length += MathUtils.distance(
                source_contour[i], source_contour[i - 1]
            )

        # Initialize with first point mapping
        control_points, warped_points = [source_contour[0]], [start]
        current_arc_length = 0
        previous_point = None
        for i in range(1, total_points):
            boundary_point, previous_point = source_contour[i], source_contour[i - 1]
            edge_length = MathUtils.distance(boundary_point, previous_point)

            # TODO: figure out an alternative to support maxPoints
            current_arc_length += edge_length
            length_ratio = current_arc_length / contour_length
            warped_point = MathUtils.get_point_on_line_by_ratio(
                warped_line, length_ratio
            )
            control_points.append(boundary_point)
            warped_points.append(warped_point)

        if len(warped_points) > max_points:
            msg = f"len(warped_points)={len(warped_points)} > max_points={max_points}"
            raise RuntimeError(msg)

        # Assert that the float error is not skewing the estimations badly
        allowed_error = 0.02
        if (
            MathUtils.distance(warped_points[-1], end) / warped_line_length
            > allowed_error
        ):
            msg = f"{warped_points[-1]} != {end}"
            raise RuntimeError(msg)

        return control_points, warped_points

    @staticmethod
    def split_patch_contour_on_corners(patch_corners, source_contour):
        ordered_patch_corners, _ = MathUtils.order_four_points(
            patch_corners, dtype="float32"
        )

        # TODO: consider snapping the corners to the contour
        # TODO: consider using split from shapely after snap_corners

        source_contour = np.float32(source_contour)

        edge_contours_map = {
            EdgeType.TOP: [],
            EdgeType.RIGHT: [],
            EdgeType.BOTTOM: [],
            EdgeType.LEFT: [],
        }
        edge_line_strings = {}
        for i, edge_type in enumerate(EDGE_TYPES_IN_ORDER):
            edge_line_strings[edge_type] = LineString(
                [ordered_patch_corners[i], ordered_patch_corners[(i + 1) % 4]]
            )

        for boundary_point in source_contour:  # pyright: ignore [reportGeneralTypeIssues]
            edge_distances = [
                (
                    Point(boundary_point).distance(edge_line_strings[edge_type]),
                    edge_type,
                )
                for edge_type in EDGE_TYPES_IN_ORDER
            ]
            min_distance, nearest_edge_type = min(edge_distances)
            warn_distance = 10
            distance_warning = "*" if min_distance > warn_distance else ""
            logger.debug(
                f"boundary_point={boundary_point}\t nearest_edge_type={nearest_edge_type}\t min_distance={min_distance:.2f}{distance_warning}"
            )
            # TODO: Each edge contour's points should be in the clockwise order
            edge_contours_map[nearest_edge_type].append(tuple(boundary_point))

        # Add corner points and ensure clockwise order
        for i, edge_type in enumerate(EDGE_TYPES_IN_ORDER):
            start_point, end_point = (
                ordered_patch_corners[i],
                ordered_patch_corners[(i + 1) % 4],
            )
            edge_contour = edge_contours_map[edge_type]

            if len(edge_contour) == 0:
                logger.warning(ordered_patch_corners, source_contour, edge_contours_map)
                logger.warning(
                    f"No closest points found for {edge_type}: {edge_contours_map}"
                )
            # Ensure correct order
            elif MathUtils.distance(start_point, edge_contour[-1]) < MathUtils.distance(
                start_point, edge_contour[0]
            ):
                edge_contours_map[edge_type].reverse()

            # Each contour should necessarily start & end with a corner point
            edge_contours_map[edge_type].insert(0, tuple(start_point))
            edge_contours_map[edge_type].append(tuple(end_point))

        return ordered_patch_corners, edge_contours_map

    @staticmethod
    def get_vstack_image_grid(debug_vstack):
        padded_hstack = [
            ImageUtils.get_padded_hstack(hstack) for hstack in debug_vstack
        ]
        return ImageUtils.get_padded_vstack(padded_hstack)

    @staticmethod
    def get_padded_hstack(hstack):
        max_height = max(image.shape[0] for image in hstack)
        padded_hstack = [
            ImageUtils.pad_image_to_height(image, max_height) for image in hstack
        ]

        return np.hstack(padded_hstack)

    @staticmethod
    def get_padded_vstack(vstack):
        max_width = max(image.shape[1] for image in vstack)
        padded_vstack = [
            ImageUtils.pad_image_to_width(image, max_width) for image in vstack
        ]

        return np.vstack(padded_vstack)

    @staticmethod
    def pad_image_to_height(image, max_height, value=CLR_WHITE):
        return cv2.copyMakeBorder(
            image,
            0,
            max_height - image.shape[0],
            0,
            0,
            cv2.BORDER_CONSTANT,
            value,
        )

    @staticmethod
    def pad_image_to_width(image, max_width, value=CLR_WHITE):
        # Pads from the right side
        return cv2.copyMakeBorder(
            image,
            0,
            0,
            0,
            max_width - image.shape[1],
            cv2.BORDER_CONSTANT,
            value,
        )

    @staticmethod
    def pad_image_from_center(image, padding_width, padding_height=0, value=255):
        # TODO: support colored images for this util
        input_height, input_width = image.shape[:2]
        pad_range = [
            padding_height,
            padding_height + input_height,
            padding_width,
            padding_width + input_width,
        ]
        white_image = value * np.ones(
            (padding_height * 2 + input_height, padding_width * 2 + input_width),
            np.uint8,
        )
        white_image[pad_range[0] : pad_range[1], pad_range[2] : pad_range[3]] = image

        return white_image, pad_range

    @staticmethod
    def clip_zone_to_image_bounds(rectangle, image):
        h, w = image.shape[:2]
        zone_start, zone_end = rectangle
        # Clip to Image top left
        zone_start = [max(0, zone_start[0]), max(0, zone_start[1])]
        zone_end = [max(0, zone_end[0]), max(0, zone_end[1])]
        # Clip to Image bottom right
        zone_start = [min(w, zone_start[0]), min(h, zone_start[1])]
        zone_end = [min(w, zone_end[0]), min(h, zone_end[1])]
        return [zone_start, zone_end]

    @staticmethod
    def rotate(image, rotation, keep_original_shape=False):
        if keep_original_shape:
            image_shape = image.shape[0:2]
            image = cv2.rotate(image, rotation)
            return ImageUtils.resize_to_shape(image_shape, image)
        return cv2.rotate(image, rotation)

    @staticmethod
    def overlay_image(image1, image2, transparency=0.5):
        overlay = image1.copy()
        cv2.addWeighted(
            overlay,
            transparency,
            image2,
            1 - transparency,
            0,
            overlay,
        )
        return overlay
