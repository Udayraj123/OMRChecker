# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from src.algorithm.template.detection.text_reader import TextReader


class TextBarcode(TextReader):
    """Barcode readers (pyzbar) share the TextReader contract and normaliser."""
