# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field-string range parsing: malformed ranges must raise the configuration error."""

from __future__ import annotations

import pytest

from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import parse_field_string


def test_expands_inclusive_range() -> None:
    assert parse_field_string("q1..3") == ["q1", "q2", "q3"]


def test_plain_label_is_returned_unchanged() -> None:
    assert parse_field_string("Roll") == ["Roll"]


def test_reversed_range_raises_configuration_error() -> None:
    with pytest.raises(InputConfigurationError, match="Invalid range"):
        parse_field_string("q3..1")


@pytest.mark.parametrize("label", ["q.3", "q1..", "x1.2", "q1.x"])
def test_malformed_range_raises_configuration_error(label: str) -> None:
    with pytest.raises(InputConfigurationError, match=label):
        parse_field_string(label)
