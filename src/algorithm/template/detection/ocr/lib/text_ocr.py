# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import re
from typing import Never


class TextOCR:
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
        # strip out non-ASCII text so we can draw the text on the image
        # using OpenCV
        return "".join([c for c in text if ord(c) < 128])

    @staticmethod
    def filter_text(text, charset) -> str:
        return "".join([c for c in text if c in charset])

    @staticmethod
    def normalize_text(
        text, clear_whitespace=False, max_length=None, charset=None
    ) -> str:
        stripped_text = text.strip()
        cleaned_text = TextOCR.clean_text(stripped_text)

        if clear_whitespace:
            cleaned_text = re.sub("\\s{2,}", " ", cleaned_text)

        if charset is not None:
            cleaned_text = TextOCR.filter_text(cleaned_text, charset)

        # Clip the given text to max length
        if max_length is not None and len(cleaned_text) > max_length:
            cleaned_text = cleaned_text[:max_length]

        return cleaned_text
