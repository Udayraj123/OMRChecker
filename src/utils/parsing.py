# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from copy import deepcopy
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
from deepmerge.merger import Merger
from dotmap import DotMap

from src.schemas.defaults import CONFIG_DEFAULTS, TEMPLATE_DEFAULTS
from src.schemas.defaults.evaluation import EVALUATION_CONFIG_DEFAULTS
from src.utils.constants import SUPPORTED_PROCESSOR_NAMES
from src.utils.exceptions import InputConfigurationError
from src.utils.field_string import (
    STATUS_MALFORMED,
    STATUS_REVERSED,
    expand_field_range,
    split_field_range,
)
from src.utils.file import load_json
from src.utils.validations import (
    validate_config_json,
    validate_evaluation_json,
    validate_template_json,
)

OVERRIDE_MERGER = Merger(
    # pass in a list of tuples,with the
    # strategies you are looking to apply
    # to each type.
    [(dict, ["merge"])],
    # next, choose the fallback strategies,
    # applied to all other types:
    ["override"],
    # finally, choose the strategies in
    # the case where the types conflict:
    ["override"],
)


def open_config_with_defaults(config_path, args) -> DotMap:
    output_mode = args["outputMode"]
    debug_mode = args["debug"]
    user_tuning_config = load_json(config_path)
    defaults_from_args = {
        "outputs": {
            "output_mode": output_mode,
            "show_logs_by_type": {
                "debug": debug_mode,
            },
        }
    }
    # Note: precedence: file > args > CONFIG_DEFAULTS
    user_tuning_config = OVERRIDE_MERGER.merge(defaults_from_args, user_tuning_config)
    user_tuning_config = OVERRIDE_MERGER.merge(
        deepcopy(CONFIG_DEFAULTS), user_tuning_config
    )

    validate_config_json(user_tuning_config, config_path)

    # Inject config path
    user_tuning_config["path"] = config_path

    # Broadcast the default boolean into preprocessor-wise boolean
    show_preprocessors_diff = user_tuning_config["outputs"]["show_preprocessors_diff"]
    if isinstance(show_preprocessors_diff, bool):
        user_tuning_config["outputs"]["show_preprocessors_diff"] = dict.fromkeys(
            SUPPORTED_PROCESSOR_NAMES, show_preprocessors_diff
        )

    # https://github.com/drgrib/dotmap/issues/74
    return DotMap(user_tuning_config, _dynamic=False)


def template_mapping_with_defaults(user_template: dict[str, Any]) -> dict[str, Any]:
    """Merge template defaults without reading a path (editor / PWA)."""
    return OVERRIDE_MERGER.merge(deepcopy(TEMPLATE_DEFAULTS), user_template)


def open_template_with_defaults(template_path) -> dict[str, Any]:
    user_template = template_mapping_with_defaults(load_json(template_path))
    validate_template_json(user_template, template_path)
    return user_template


def evaluation_mapping_with_defaults(
    user_evaluation_config: dict[str, Any],
    *,
    label: str = "<memory>",
) -> dict[str, Any]:
    """Merge evaluation defaults and validate without reading a path."""
    merged = OVERRIDE_MERGER.merge(
        deepcopy(EVALUATION_CONFIG_DEFAULTS), user_evaluation_config
    )
    validate_evaluation_json(merged, label)
    return merged


def open_evaluation_with_defaults(evaluation_path) -> dict[str, Any]:
    return evaluation_mapping_with_defaults(
        load_json(evaluation_path),
        label=str(evaluation_path),
    )


def parse_fields(key, fields):
    parsed_fields = []
    seen_fields = set()
    for field_string in fields:
        expanded_fields = parse_field_string(field_string)
        new_fields = set(expanded_fields)
        if not seen_fields.isdisjoint(new_fields):
            msg = f"Given field string '{field_string}' has overlapping field(s) with other fields in '{key}': {fields}"
            raise InputConfigurationError(msg)
        seen_fields.update(new_fields)
        parsed_fields.extend(expanded_fields)
    return parsed_fields


def parse_field_string(field_string) -> list[str]:
    parsed = split_field_range(field_string)
    if parsed.status == STATUS_MALFORMED:
        msg = f"Malformed range in fields string: '{field_string}'"
        raise InputConfigurationError(msg)
    if parsed.status == STATUS_REVERSED:
        msg = f"Invalid range in fields string: '{field_string}', start: {parsed.start} is not less than end: {parsed.end}"
        raise InputConfigurationError(msg)
    return expand_field_range(parsed)


def parse_float_or_fraction(number_or_fraction) -> float:
    if isinstance(number_or_fraction, str) and "/" in number_or_fraction:
        return float(Fraction(number_or_fraction))
    return float(number_or_fraction)


def default_dump(obj) -> bool | dict[str, Any] | str:
    return (
        bool(obj)
        if isinstance(obj, np.bool_)
        else (
            obj.to_json()
            if hasattr(obj, "to_json")
            else obj.__dict__
            if hasattr(obj, "__dict__")
            else obj
        )
    )


def table_to_df(table) -> pd.DataFrame:
    data = {col.header: col._cells for col in table.columns}  # noqa: SLF001
    return pd.DataFrame(data)
