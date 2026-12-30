# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import Never

from src.algorithm.template.detection.text_normalize import (
    clean_text,
    filter_text,
    normalize_text,
)


class TextReader:
    """Contract for text-reading libraries (OCR, barcode), plus the shared text normaliser."""

    @staticmethod
    def get_all_text_detections(_image, _confidence_threshold=0.8) -> Never:
        raise NotImplementedError

    @staticmethod
    def get_single_text_detection(
        _image, _confidence_threshold=0.8, _clear_whitespace=True
    ) -> Never:
        raise NotImplementedError

    @staticmethod
    def read_texts_with_boxes(
        _image, _confidence_threshold=0.8, _sort_by_score=True
    ) -> Never:
        raise NotImplementedError

    @staticmethod
    def clean_text(text: str) -> str:
        return clean_text(text)

    @staticmethod
    def filter_text(text: str, charset: str) -> str:
        return filter_text(text, charset)

    @staticmethod
    def normalize_text(
        text: str,
        clear_whitespace: bool = False,  # noqa: FBT001 - keyword use in callers
        max_length: int | None = None,
        charset: str | None = None,
    ) -> str:
        return normalize_text(text, clear_whitespace, max_length, charset)
