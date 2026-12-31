# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from typing import Any, override

import cv2

from src.algorithm.template.detection.base.detection import TextDetection
from src.algorithm.template.detection.ocr.lib.text_ocr import TextOCR
from src.algorithm.template.detection.text_candidate import (
    TextCandidate,
    best_candidate,
    filter_candidates,
    sort_candidates,
)
from src.utils.logger import logger
from src.utils.math import MathUtils

# (config.ocr / field-block JSON key, option name, cast, default)
_OCR_OPTION_SPECS: tuple[tuple[str, str, Any, Any], ...] = (
    ("confidenceThreshold", "confidence_threshold", float, 0.8),
    ("useOtsu", "use_otsu", bool, True),
    ("upscale", "upscale", float, 3.0),
    ("allowlist", "allowlist", lambda value: str(value or ""), ""),
)


class EasyOCR(TextOCR):
    reader: Any = None

    @staticmethod
    def initialize() -> Any:  # noqa: ANN401
        import easyocr  # noqa: PLC0415

        # this needs to run only once to load the model into memory
        EasyOCR.reader = easyocr.Reader(["en"], gpu=True)
        return EasyOCR.reader

    @staticmethod
    def prepare_ocr_image(image, *, use_otsu: bool = False, upscale: float = 1.0):
        """Upscale, then optionally Otsu-binarize. Returns (prepared image, scale)."""
        scale = float(upscale) if upscale is not None and float(upscale) > 1 else 1.0
        prepared_image = (
            image
            if scale == 1.0
            else cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        )
        if use_otsu:
            gray = (
                cv2.cvtColor(prepared_image, cv2.COLOR_BGR2GRAY)
                if prepared_image.ndim == 3
                else prepared_image
            )
            _threshold, prepared_image = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        return prepared_image, scale

    @override
    @staticmethod
    def get_all_text_detections(image, confidence_threshold=0.8, clear_whitespace=True):
        candidates = EasyOCR.read_texts_with_boxes(image, confidence_threshold)
        return [
            EasyOCR.convert_to_text_detection(
                candidate.box, candidate.text, candidate.confidence, clear_whitespace
            )
            for candidate in candidates
        ]

    @override
    @staticmethod
    def get_single_text_detection(
        image,
        confidence_threshold=0.8,
        clear_whitespace=True,
        *,
        use_otsu=False,
        upscale=1.0,
        allowlist="",
    ):
        # TODO: support concatenating nearby boxes within a distance param? (concatenateWithinDistance, order: topLeftDiagonal)

        # We will currently rely on easyocr that it is able to cluster nearby texts despite font issues.
        candidates = EasyOCR.read_candidates(
            image, use_otsu=use_otsu, upscale=upscale, allowlist=allowlist
        )
        candidate = best_candidate(candidates, confidence_threshold)
        if candidate is None:
            return None

        return EasyOCR.convert_to_text_detection(
            candidate.box, candidate.text, candidate.confidence, clear_whitespace
        )

    @override
    @staticmethod
    def read_texts_with_boxes(image, confidence_threshold=0.8, sort_by_score=True):
        confident_candidates = filter_candidates(
            EasyOCR.read_candidates(image), confidence_threshold
        )
        return (
            sort_candidates(confident_candidates)
            if sort_by_score
            else confident_candidates
        )

    @staticmethod
    def read_candidates(
        image, *, use_otsu=False, upscale=1.0, allowlist=""
    ) -> list[TextCandidate]:
        # The only library call: every read, with no threshold applied.
        reader = EasyOCR.reader
        if reader is None:
            logger.info("Initializing EasyOCR reader...")
            reader = EasyOCR.initialize()
        prepared_image, scale = EasyOCR.prepare_ocr_image(
            image, use_otsu=use_otsu, upscale=upscale
        )
        readings = (
            reader.readtext(prepared_image, allowlist=allowlist)
            if allowlist
            else reader.readtext(prepared_image)
        )
        return [
            TextCandidate(
                text=text,
                box=_scaled_box(box, scale),
                polygon=_scaled_box(box, scale),
                confidence=score,
            )
            for (box, text, score) in readings
        ]

    @staticmethod
    def convert_to_text_detection(box, text, score, clear_whitespace):
        ordered_box, _ordered_indices = MathUtils.order_four_points(box)

        # Since easyocr doesn't return polygon points, we pass the box as the closest value.
        polygon_points = ordered_box

        # Process to a cv2 printable text
        processed_text = TextOCR.normalize_text(text, clear_whitespace)

        return TextDetection(processed_text, ordered_box, polygon_points, score)


def _scaled_box(box, scale: float) -> Any:  # noqa: ANN401
    """Map a box read on the upscaled image back to input-image coordinates."""
    if scale == 1.0:
        return box
    return [[float(x) / scale, float(y) / scale] for x, y in box]


def resolve_ocr_read_options(tuning_config, field_block) -> dict[str, Any]:
    """Merge ``config.ocr`` with optional per-field-block overrides."""
    ocr_config = getattr(tuning_config, "ocr", None)
    overrides = getattr(field_block, "ocr", None) or {}
    options: dict[str, Any] = {}
    for json_key, option_name, cast, default in _OCR_OPTION_SPECS:
        if json_key in overrides:
            option_value = overrides[json_key]
        elif ocr_config is not None:
            option_value = getattr(ocr_config, json_key, default)
        else:
            option_value = default
        options[option_name] = cast(option_value)
    return options
