# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from src.algorithm.evaluation.evaluation_config import EvaluationConfig
from src.utils.exceptions import InputConfigurationError


def create_config_with_sets(*conditional_sets) -> EvaluationConfig:
    config = object.__new__(EvaluationConfig)
    config.conditional_sets = list(conditional_sets)
    return config


def create_set(name, format_string, match_regex):
    return (name, {"formatString": format_string, "matchRegex": match_regex})


def test_matching_set_is_first_match() -> None:
    config = create_config_with_sets(
        create_set("Set A", "{q1}", "^A$"), create_set("Set B", "{q1}", "^B$")
    )
    assert config.get_matching_set({"q1": "B"}, Path("sheet.jpg")) == "Set B"


def test_no_matching_set_returns_none() -> None:
    config = create_config_with_sets(create_set("Set A", "{file_name}", "^x"))
    assert config.get_matching_set({"q1": "B"}, Path("sheet.jpg")) is None


@pytest.mark.parametrize(
    ("format_string", "match_regex"),
    [("{missing_field}", "A"), ("{q1}", "(unclosed"), ("{0}", "A")],
)
def test_invalid_matcher_raises_instead_of_using_default_set(
    format_string, match_regex
) -> None:
    config = create_config_with_sets(
        create_set("Set A", format_string, match_regex),
        create_set("Set B", "{q1}", "B"),
    )
    with pytest.raises(InputConfigurationError, match="Set A"):
        config.get_matching_set({"q1": "B"}, Path("sheet.jpg"))
