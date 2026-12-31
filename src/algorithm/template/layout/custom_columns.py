# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Pure CSV-column assembly for custom labels. No I/O, so python2ts can translate it
# (see AGENTS.md, Python to TypeScript porting).

from src.utils.checked_access import contains, require_key, set_key


def concatenate_custom_columns(
    raw_response: dict[str, str],
    custom_labels: dict[str, list[str]],
    non_custom_labels: list[str],
) -> dict[str, str]:
    concatenated: dict[str, str] = {}
    for field_label, concatenate_keys in custom_labels.items():
        values = [require_key(raw_response, key) for key in concatenate_keys]
        set_key(concatenated, field_label, "".join(values))
    # Items, not indexing: the layout puts every non-custom label in raw_response.
    for field_label, value in raw_response.items():
        if contains(field_label, non_custom_labels):
            set_key(concatenated, field_label, value)
    return concatenated


def non_custom_labels(
    all_labels: list[str], custom_labels: dict[str, list[str]]
) -> list[str]:
    constituents: list[str] = []
    for labels in custom_labels.values():
        constituents.extend(labels)
    return [label for label in all_labels if not contains(label, constituents)]
