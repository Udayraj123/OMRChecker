# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Output column order for the CSV: a custom order, or a sort of every template label.

Port scope: no regex, no I/O, no logging, so python2ts can translate it. The label key
splits a label into its leading non-digit text and its trailing digits, as the former
regex (non-digits, then digits) did, using ASCII digits (see src/utils/field_string.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.checked_access import contains
from src.utils.field_string import is_digit_char


@dataclass(frozen=True)
class LabelKey:
    prefix: str
    number: int


def first_text_index(field_label: str, start: int) -> int:
    for index in range(start, len(field_label)):
        if not is_digit_char(field_label[index : index + 1]):
            return index
    return len(field_label)


def first_digit_index(field_label: str, start: int) -> int:
    for index in range(start, len(field_label)):
        if is_digit_char(field_label[index : index + 1]):
            return index
    return len(field_label)


def split_label_key(field_label: str) -> LabelKey:
    text_start = first_text_index(field_label, 0)
    if text_start == len(field_label):
        msg = f"Output column has no label text: '{field_label}'"
        raise ValueError(msg)
    digits_start = first_digit_index(field_label, text_start)
    digits_end = first_text_index(field_label, digits_start)
    prefix = field_label[text_start:digits_start]
    digits = field_label[digits_start:digits_end]
    number = int(digits) if len(digits) > 0 else 0
    return LabelKey(prefix, number)


def label_text(field_label: str) -> str:
    return field_label


def label_prefix(field_label: str) -> str:
    return split_label_key(field_label).prefix


def label_number(field_label: str) -> int:
    return split_label_key(field_label).number


def sorted_output_columns(
    all_template_columns: list[str], sort_type: str, sort_order: str
) -> list[str]:
    reverse = sort_order == "DESC"
    if sort_type == "ALPHANUMERIC":
        # Stable sorts by number, then by prefix, give the order by (prefix, number).
        by_number = sorted(all_template_columns, key=label_number, reverse=reverse)
        return sorted(by_number, key=label_prefix, reverse=reverse)
    return sorted(all_template_columns, key=label_text, reverse=reverse)


def missing_output_columns(
    output_columns: list[str], custom_columns: list[str], parsed_labels: list[str]
) -> list[str]:
    not_custom: list[str] = []
    for column in output_columns:
        if not contains(column, custom_columns):
            not_custom.append(column)  # noqa: PERF401 - port scope: no comprehensions
    absent: list[str] = []
    for column in not_custom:
        if not contains(column, parsed_labels):
            absent.append(column)  # noqa: PERF401 - port scope: no comprehensions
    missing: list[str] = []
    for column in absent:
        if not contains(column, missing):
            missing.append(column)
    return sorted(missing, key=label_text)
