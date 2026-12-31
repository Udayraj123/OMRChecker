# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure text cleanup for OCR and barcode reads. It avoids `re` and `str.strip`, so the TypeScript port
# generates the same code: whitespace is the explicit set below (CPython str.isspace), and `\s{2,}`
# is decided per character from its neighbours. The fixture gate checks every code point against CPython.
from src.utils.checked_access import contains, require_index

ASCII_LIMIT = 128
# Code points for which CPython's str.isspace() is true.
PYTHON_WHITESPACE = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def is_python_space(char: str) -> bool:
    return contains(char, PYTHON_WHITESPACE)


def characters(text: str) -> list[str]:
    # Iterating through a list keeps the generated TypeScript on arrays, not on strings.
    return [require_index(text, index) for index in range(len(text))]


def clean_text(text: str) -> str:
    # Non-ASCII text is removed so the text can be drawn with OpenCV.
    return "".join([char for char in characters(text) if ord(char) < ASCII_LIMIT])


def filter_text(text: str, charset: str) -> str:
    return "".join([char for char in characters(text) if contains(char, charset)])


def strip_text(text: str) -> str:
    kept = [
        index
        for index in range(len(text))
        if not is_python_space(require_index(text, index))
    ]
    if len(kept) == 0:
        return ""
    return text[require_index(kept, 0) : require_index(kept, len(kept) - 1) + 1]


def collapse_piece(text: str, index: int) -> str:
    # One character of `re.sub("\\s{2,}", " ", text)`: a run of spaces becomes one space.
    char = require_index(text, index)
    if not is_python_space(char):
        return char
    if index > 0 and is_python_space(require_index(text, index - 1)):
        return ""
    if index + 1 < len(text) and is_python_space(require_index(text, index + 1)):
        return " "
    return char


def collapse_space_runs(text: str) -> str:
    return "".join([collapse_piece(text, index) for index in range(len(text))])


def clip_text(text: str, max_length: int | None) -> str:
    if max_length is None or len(text) <= max_length:
        return text
    return text[:max_length]


def normalize_text(
    text: str,
    clear_whitespace: bool = False,  # noqa: FBT001 - positional for the generator
    max_length: int | None = None,
    charset: str | None = None,
) -> str:
    cleaned = clean_text(strip_text(text))
    spaced = collapse_space_runs(cleaned) if clear_whitespace else cleaned
    filtered = spaced if charset is None else filter_text(spaced, charset)
    return clip_text(filtered, max_length)
