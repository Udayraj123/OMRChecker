# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, Any, overload

import cv2
import numpy as np
from matplotlib import pyplot as plt

from src.algorithm.template.layout.layout_geometry import LayoutPoint
from src.processors.constants import EDGE_TYPES_IN_ORDER, EdgeType
from src.utils import image_ops
from src.utils.checksum import print_file_checksum
from src.utils.constants import CLR_WHITE
from src.utils.contour_arc import destinations_for_contour
from src.utils.corner_adapters import corners_from_lists
from src.utils.corner_geometry import (
    compute_warp_box_dimensions,
    compute_warp_destination_points,
    corners_to_lists,
)
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import logger
from src.utils.runtime_profile import require_capability

if TYPE_CHECKING:
    from types import ModuleType

    import pymupdf

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from cv2.typing import MatLike
    from dotmap import DotMap

plt.rcParams["figure.figsize"] = (10.0, 8.0)


def _import_pymupdf() -> ModuleType:
    """Lazy import so non-PDF runs (and Pyodide) do not need the wheel at import time."""
    try:
        import pymupdf  # noqa: PLC0415
    except ModuleNotFoundError as error:
        msg = (
            "PDF input requires the pymupdf package. "
            "Install it or convert the PDF to images first."
        )
        raise InputConfigurationError(msg) from error
    return pymupdf


def _as_points(rows: list) -> list[LayoutPoint]:
    return [LayoutPoint(float(row[0]), float(row[1])) for row in rows]


def _as_tuples(points: list[LayoutPoint]) -> list[tuple[float, float]]:
    return [(point.x, point.y) for point in points]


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
        require_capability("supports_pdf", feature="PDF input")
        pymupdf = _import_pymupdf()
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

        require_capability("supports_pdf", feature="PDF input")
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
        size = image_ops.resize_target_size(
            image.shape[0], image.shape[1], u_width, u_height
        )
        return image_ops.resize_image(image, int(size.width), int(size.height))

    @staticmethod
    def get_cropped_warped_rectangle_points(ordered_page_corners):
        # Note: This utility would just find a good size ratio for the cropped image to look more realistic
        # but since we're anyway resizing the image, it doesn't make much sense to use these calculations
        # Destinations give a "birds eye view" of the page; the math lives in corner_geometry.
        quad = corners_from_lists(ordered_page_corners)
        warped_points = np.array(
            corners_to_lists(compute_warp_destination_points(quad)), dtype="float32"
        )
        dimensions = compute_warp_box_dimensions(quad)
        return warped_points, (int(dimensions.x), int(dimensions.y))

    @staticmethod
    def extract_contours(find_result):
        return image_ops.extract_contours_from_find_result(find_result)

    @staticmethod
    def normalize_single(image, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX):
        if image is None:
            return None
        return image_ops.normalize_image(image, alpha, beta, norm_type)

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
        return image_ops.adjust_gamma(image, gamma)

    @staticmethod
    def get_control_destination_points_from_contour(
        source_contour, warped_line, max_points=None
    ):
        start, end = warped_line
        source_points = [LayoutPoint(float(p[0]), float(p[1])) for p in source_contour]
        budget = len(source_points) if max_points is None else max_points
        warped_points = destinations_for_contour(
            source_points,
            LayoutPoint(float(start[0]), float(start[1])),
            LayoutPoint(float(end[0]), float(end[1])),
            budget,
        )
        # The control points are the contour's own rows, in order.
        control_points = list(source_contour)
        return control_points, [[p.x, p.y] for p in warped_points]

    @staticmethod
    def split_patch_contour_on_corners(patch_corners, source_contour):
        corners = _as_points(np.asarray(patch_corners, dtype=np.float32).tolist())
        contour_points = _as_points(
            np.asarray(source_contour, dtype=np.float32).tolist()
        )
        split = image_ops.split_contour_on_corners(corners, contour_points)
        for boundary_point, found in zip(contour_points, split.nearest_edges):  # noqa: B905
            warn_distance = 10
            distance_warning = "*" if found.distance > warn_distance else ""
            logger.debug(
                f"boundary_point={(boundary_point.x, boundary_point.y)}\t nearest_edge_type={found.edge_type}\t min_distance={found.distance:.2f}{distance_warning}"
            )
        edge_contours_map = {
            EdgeType.TOP: _as_tuples(split.top),
            EdgeType.RIGHT: _as_tuples(split.right),
            EdgeType.BOTTOM: _as_tuples(split.bottom),
            EdgeType.LEFT: _as_tuples(split.left),
        }
        for edge_type in EDGE_TYPES_IN_ORDER:
            if not any(found.edge_type == edge_type for found in split.nearest_edges):
                logger.warning(
                    f"No closest points found for {edge_type}: {edge_contours_map}"
                )
        ordered_patch_corners = np.array(_as_tuples(split.corners), dtype="float32")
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
        padded = image_ops.pad_image_from_center(
            image, padding_width, padding_height, value
        )
        pad = image_ops.pad_range_from_center(
            image.shape[0], image.shape[1], padding_width, padding_height
        )
        return padded, [pad.top, pad.bottom, pad.left, pad.right]

    @staticmethod
    def clip_zone_to_image_bounds(rectangle, image):
        h, w = image.shape[:2]
        zone_start, zone_end = rectangle
        return image_ops.clip_zone_to_bounds(
            LayoutPoint(zone_start[0], zone_start[1]),
            LayoutPoint(zone_end[0], zone_end[1]),
            w,
            h,
        )

    @staticmethod
    def rotate(image, rotation, keep_original_shape=False):
        if keep_original_shape:
            return image_ops.rotate_keep_shape(image, rotation)
        return image_ops.rotate_image(image, rotation)

    @staticmethod
    def overlay_image(image1, image2, transparency=0.5):
        return image_ops.overlay_image(image1, image2, transparency)
