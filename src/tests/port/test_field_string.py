# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The pure field-range parser must agree with the former regex (see field_string_fixture)."""

from __future__ import annotations

import pytest

from src.tests.port.field_string_fixture import EXPLICIT, oracle, random_inputs
from src.utils.field_string import split_field_range


@pytest.mark.parametrize("field_string", EXPLICIT)
def test_explicit_inputs_match_the_regex(field_string: str) -> None:
    parsed = split_field_range(field_string)
    assert (parsed.status, parsed.prefix, parsed.start, parsed.end) == oracle(
        field_string
    )


def test_random_inputs_match_the_regex() -> None:
    for field_string in random_inputs():
        parsed = split_field_range(field_string)
        assert (parsed.status, parsed.prefix, parsed.start, parsed.end) == oracle(
            field_string
        ), field_string


def test_non_ascii_digits_are_label_characters() -> None:
    # Deliberate change: the old regex's Unicode digit class matched this digit.
    parsed = split_field_range("q\u06631..3")
    assert (parsed.status, parsed.prefix, parsed.start, parsed.end) == (
        "range",
        "q\u0663",
        1,
        3,
    )
