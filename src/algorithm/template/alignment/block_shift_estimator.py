# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Estimate per-field-block (dx, dy) from page zone vs optional alignment-image zone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from src.algorithm.template.alignment.alignment_zone import (
    extract_alignment_zone,
    resolve_block_alignment_margins,
    resolve_block_max_displacement,
    resolve_block_min_confidence,
    zone_from_field_block_geometry,
)
from src.algorithm.template.alignment.k_nearest_interpolation import (
    apply_k_nearest_interpolation_inplace,
)
from src.ml.block_shift_constants import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_MAX_SHIFT_PX,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SIFT_VETO_MAX_AGREE_PX,
)
from src.ml.weights_cache import (
    clear_weights_cache,
    load_cached_weights,
    resolve_weights_path,
)
from src.utils.exceptions import InputConfigurationError
from src.utils.image import ImageUtils
from src.utils.logger import logger

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from cv2.typing import MatLike
    from dotmap import DotMap
    from torch import nn

    from src.algorithm.template.template import Template


@dataclass(frozen=True)
class BlockShiftEstimateRequest:
    field_block: object
    page_zone_gray: MatLike
    reference_zone_gray: MatLike | None
    max_displacement: int
    margins: Mapping[str, float]
    config: DotMap
    min_confidence: float = DEFAULT_MIN_CONFIDENCE


class BlockShiftEstimator(Protocol):
    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        """Return [dx, dy] and write the same shift onto the block's scan boxes."""
        ...


class NullBlockShiftEstimator:
    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        del request
        return np.asarray([0, 0], dtype=np.int32)


class OracleBlockShiftEstimator:
    """Training / tests: apply a known shift without looking at the crops."""

    def __init__(self, shift_xy: tuple[int, int]) -> None:
        self.shift_xy = shift_xy

    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        write_shift_to_scan_boxes(request.field_block, self.shift_xy)
        return np.asarray(self.shift_xy, dtype=np.int32)


class SiftBlockShiftEstimator:
    """Classical matcher: page zone vs gray_alignment_image zone."""

    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        if request.reference_zone_gray is None:
            msg = "SiftBlockShiftEstimator requires a reference zone (alignment image)"
            raise ValueError(msg)
        return apply_k_nearest_interpolation_inplace(
            request.field_block,
            request.page_zone_gray,
            request.reference_zone_gray,
            request.max_displacement,
            request.margins,
            request.config,
        )


def write_shift_to_scan_boxes(field_block: object, shift_xy: tuple[int, int]) -> None:
    for field in getattr(field_block, "fields", []):
        for scan_box in field.scan_boxes:
            scan_box.shifts = [int(shift_xy[0]), int(shift_xy[1])]


class MlBlockShiftEstimator:
    """Optional net: page zone + alignment-image zone → integer (dx, dy)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        input_size: int,
        max_shift_px: float,
        sift_veto_enabled: bool = False,
        sift_veto_max_agree_px: int = DEFAULT_SIFT_VETO_MAX_AGREE_PX,
    ) -> None:
        self.model = model
        self.input_size = input_size
        self.max_shift_px = max_shift_px
        self.sift_veto_enabled = sift_veto_enabled
        self.sift_veto_max_agree_px = sift_veto_max_agree_px

    def estimate_block_shift(self, request: BlockShiftEstimateRequest) -> np.ndarray:
        if request.reference_zone_gray is None:
            msg = "MlBlockShiftEstimator requires a reference zone (alignment image)"
            raise ValueError(msg)
        from src.ml.block_shift_confidence import (  # noqa: PLC0415
            block_shift_match_confidence,
            select_block_shift_with_veto,
        )
        from src.ml.block_shift_model import (  # noqa: PLC0415
            BlockShiftPredictOptions,
            predict_block_shift_xy,
        )

        ml_shift = predict_block_shift_xy(
            self.model,
            request.page_zone_gray,
            request.reference_zone_gray,
            BlockShiftPredictOptions(
                max_displacement=request.max_displacement,
                input_size=self.input_size,
                max_shift_px=self.max_shift_px,
            ),
        )
        if self.sift_veto_enabled:
            sift_shift = _try_sift_shift(request)
            shift_xy = select_block_shift_with_veto(
                request.page_zone_gray,
                request.reference_zone_gray,
                ml_shift=ml_shift,
                sift_shift=sift_shift,
                max_agree_px=self.sift_veto_max_agree_px,
                min_confidence=request.min_confidence,
            )
        elif request.min_confidence > 0:
            confidence = block_shift_match_confidence(
                request.page_zone_gray,
                request.reference_zone_gray,
                ml_shift,
            )
            if confidence < request.min_confidence:
                logger.warning(
                    "block_shift rejected for %s: confidence %.3f < minConfidence %.3f",
                    getattr(request.field_block, "name", "?"),
                    confidence,
                    request.min_confidence,
                )
                shift_xy = (0, 0)
            else:
                shift_xy = ml_shift
        else:
            shift_xy = ml_shift
        write_shift_to_scan_boxes(request.field_block, shift_xy)
        return np.asarray(shift_xy, dtype=np.int32)


def _try_sift_shift(request: BlockShiftEstimateRequest) -> tuple[int, int] | None:
    """Best-effort classical shift; does not write scan boxes (veto is read-only)."""
    if request.reference_zone_gray is None:
        return None
    try:
        shifts = apply_k_nearest_interpolation_inplace(
            request.field_block,
            request.page_zone_gray,
            request.reference_zone_gray,
            request.max_displacement,
            request.margins,
            request.config,
            write_shifts=False,
        )
    except Exception:  # noqa: BLE001 - veto must not fail the sheet
        return None
    return (int(shifts[0]), int(shifts[1]))


def _block_shift_corrector_settings(template: object) -> object | None:
    tuning = getattr(template, "tuning_config", None)
    if tuning is None:
        return None
    extensions = getattr(tuning, "extensions", None)
    if extensions is None:
        return None
    training = getattr(extensions, "training", None)
    if training is None:
        return None
    return getattr(training, "block_shift_corrector", None)


def resolve_block_shift_weights(template: object) -> Path:
    settings = _block_shift_corrector_settings(template)
    if settings is None:
        msg = "block_shift_corrector settings missing from config"
        raise InputConfigurationError(msg)
    config_path = getattr(getattr(template, "tuning_config", None), "path", None)
    return resolve_weights_path(
        str(getattr(settings, "weights", "") or ""),
        config_path=config_path,
        setting_name="extensions.training.block_shift_corrector.weights",
    )


_ESTIMATOR_CACHE: dict[tuple[Any, ...], BlockShiftEstimator] = {}


def load_cached_block_shift_model(
    weights_path: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    from src.ml.block_shift_model import load_block_shift_weights  # noqa: PLC0415

    return load_cached_weights(
        weights_path,
        load_block_shift_weights,
        import_error_message=(
            "block_shift_corrector requires torch; install with "
            "`uv sync --extra easyocr` (or add torch) before enabling it"
        ),
    )


def clear_block_shift_model_cache() -> None:
    clear_weights_cache()
    _ESTIMATOR_CACHE.clear()


def resolve_block_shift_estimator(template: object) -> BlockShiftEstimator:
    """ML when enabled; else SIFT if alignment image loaded; else no-op.

    ML estimators are cached by (weights, input_size, max_shift, veto settings) so
    multi-sheet directory runs reuse the same instance after the first resolve.
    """
    settings = _block_shift_corrector_settings(template)
    if settings is not None and bool(getattr(settings, "enabled", False)):
        weights_path = resolve_block_shift_weights(template)
        model, metadata = load_cached_block_shift_model(weights_path)
        input_size = int(
            getattr(
                settings, "input_size", metadata.get("input_size", DEFAULT_INPUT_SIZE)
            )
        )
        max_shift_px = float(metadata.get("max_shift_px", DEFAULT_MAX_SHIFT_PX))
        sift_veto = getattr(settings, "siftVeto", None)
        sift_veto_enabled = bool(getattr(sift_veto, "enabled", False))
        sift_veto_max_agree_px = int(
            getattr(sift_veto, "maxAgreePx", DEFAULT_SIFT_VETO_MAX_AGREE_PX)
        )
        cache_key = (
            str(weights_path.resolve()),
            input_size,
            max_shift_px,
            sift_veto_enabled,
            sift_veto_max_agree_px,
        )
        cached = _ESTIMATOR_CACHE.get(cache_key)
        if cached is not None:
            return cached
        estimator = MlBlockShiftEstimator(
            model,
            input_size=input_size,
            max_shift_px=max_shift_px,
            sift_veto_enabled=sift_veto_enabled,
            sift_veto_max_agree_px=sift_veto_max_agree_px,
        )
        _ESTIMATOR_CACHE[cache_key] = estimator
        return estimator
    alignment = getattr(template, "alignment", {}) or {}
    if alignment.get("gray_alignment_image") is not None:
        return SiftBlockShiftEstimator()
    return NullBlockShiftEstimator()


def estimator_requires_sift(estimator: BlockShiftEstimator) -> bool:
    return isinstance(estimator, SiftBlockShiftEstimator)


def apply_estimated_block_shifts(
    gray_image: MatLike,
    colored_image: MatLike | None,
    template: Template,
    config: DotMap,
    *,
    estimator: BlockShiftEstimator | None = None,
) -> tuple[MatLike, MatLike | None, Template]:
    """Estimate shifts per block and nudge boxes (no page warp). Images already resized."""
    chosen = (
        estimator if estimator is not None else resolve_block_shift_estimator(template)
    )
    template_margins = template.alignment["margins"]
    template_max_displacement = template.alignment["maxDisplacement"]
    gray_alignment_image = template.alignment.get("gray_alignment_image")
    settings = _block_shift_corrector_settings(template)
    config_min_confidence = float(
        getattr(settings, "minConfidence", DEFAULT_MIN_CONFIDENCE)
        if settings is not None
        else DEFAULT_MIN_CONFIDENCE
    )

    for field_block in template.field_blocks:
        field_block.shifts = [0, 0]
        field_block_alignment = field_block.alignment
        margins = resolve_block_alignment_margins(
            field_block_alignment, template_margins
        )
        max_displacement = resolve_block_max_displacement(
            field_block_alignment, template_max_displacement
        )
        if max_displacement == 0:
            continue
        min_confidence = resolve_block_min_confidence(
            field_block_alignment or {},
            template.alignment or {},
            config_min_confidence,
        )

        zone = zone_from_field_block_geometry(
            field_block.bounding_box_origin,
            field_block.bounding_box_dimensions,
            margins,
        )
        logger.debug(
            field_block.name,
            field_block.to_json(),
            gray_image.shape,
            None if gray_alignment_image is None else gray_alignment_image.shape,
            (zone.left, zone.top),
            (zone.right, zone.bottom),
        )
        page_zone = extract_alignment_zone(gray_image, zone)
        reference_zone = (
            None
            if gray_alignment_image is None
            else extract_alignment_zone(gray_alignment_image, zone)
        )
        average_shifts = chosen.estimate_block_shift(
            BlockShiftEstimateRequest(
                field_block=field_block,
                page_zone_gray=page_zone,
                reference_zone_gray=reference_zone,
                max_displacement=max_displacement,
                margins=margins,
                config=config,
                min_confidence=min_confidence,
            )
        )
        logger.debug(
            "field_block",
            field_block.name,
            field_block.bounding_box_origin,
            field_block.bounding_box_dimensions,
            average_shifts,
        )

    return gray_image, colored_image, template


def apply_template_alignment_with_estimator(
    gray_image: MatLike,
    colored_image: MatLike | None,
    template: Template,
    config: DotMap,
    *,
    estimator: BlockShiftEstimator | None = None,
) -> tuple[MatLike, MatLike | None, Template]:
    """Resize page + alignment image, then run apply_estimated_block_shifts."""
    gray_alignment_image = template.alignment.get("gray_alignment_image")
    colored_alignment_image = template.alignment.get("colored_alignment_image")
    resized = ImageUtils.resize_to_dimensions(
        template.template_dimensions,
        gray_image,
        colored_image,
        gray_alignment_image,
        colored_alignment_image,
    )
    gray_image, colored_image, gray_alignment_image, colored_alignment_image = resized
    if gray_alignment_image is not None:
        template.alignment["gray_alignment_image"] = gray_alignment_image
    if colored_alignment_image is not None:
        template.alignment["colored_alignment_image"] = colored_alignment_image
    return apply_estimated_block_shifts(
        gray_image, colored_image, template, config, estimator=estimator
    )
