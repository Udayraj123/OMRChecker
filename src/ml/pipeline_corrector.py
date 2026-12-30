# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Production hook: optional corner-drift nudge before classical field reading."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

from src.ml.distortion import compute_distortion_homography
from src.ml.geometry_corrector import (
    MODEL_INPUT_SIZE,
    load_model_weights,
    predict_corner_offsets,
)
from src.ml.sample_sheets import draw_scan_box_mask, shift_scan_boxes_by_homography
from src.ml.weights_cache import (
    clear_weights_cache,
    load_cached_weights,
    resolve_weights_path,
)
from src.utils.exceptions import InputConfigurationError

if TYPE_CHECKING:
    from pathlib import Path

    from cv2.typing import MatLike
    from torch import nn

    from src.algorithm.template.template import Template


class GeometryCorrectorSettings(Protocol):
    enabled: bool
    weights: str
    refinement_steps: int


def _geometry_corrector_settings(
    template: Template,
) -> GeometryCorrectorSettings | None:
    extensions = getattr(template.tuning_config, "extensions", None)
    if extensions is None:
        return None
    training = getattr(extensions, "training", None)
    if training is None:
        return None
    settings = getattr(training, "geometry_corrector", None)
    if settings is None:
        return None
    return cast("GeometryCorrectorSettings", settings)


def resolve_geometry_corrector_weights(template: Template) -> Path:
    settings = _geometry_corrector_settings(template)
    if settings is None:
        msg = "geometry_corrector settings missing from config"
        raise InputConfigurationError(msg)
    return resolve_weights_path(
        str(settings.weights or ""),
        config_path=getattr(template.tuning_config, "path", None),
        setting_name="extensions.training.geometry_corrector.weights",
    )


def load_cached_geometry_corrector(
    weights_path: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    return load_cached_weights(
        weights_path,
        load_model_weights,
        import_error_message=(
            "geometry_corrector requires torch; install with "
            "`uv sync --extra easyocr` (or add torch) before enabling it"
        ),
    )


def clear_geometry_corrector_cache() -> None:
    clear_weights_cache()


def apply_geometry_corrector_if_enabled(
    template: Template, gray_image: MatLike
) -> Template:
    """When enabled, predict corner drift and nudge scan boxes; otherwise no-op."""
    settings = _geometry_corrector_settings(template)
    if settings is None or not settings.enabled:
        return template
    weights_path = resolve_geometry_corrector_weights(template)
    model, metadata = load_cached_geometry_corrector(weights_path)
    input_size = int(metadata.get("input_size", MODEL_INPUT_SIZE))
    refinement_steps = int(settings.refinement_steps)
    layout_mask = draw_scan_box_mask(template, gray_image.shape[:2])
    corner_offsets = predict_corner_offsets(
        model, gray_image, layout_mask, refinement_steps, input_size
    )
    height, width = gray_image.shape[:2]
    drift_homography = compute_distortion_homography(width, height, corner_offsets)
    shift_scan_boxes_by_homography(template, drift_homography, gray_image.shape)
    return template
