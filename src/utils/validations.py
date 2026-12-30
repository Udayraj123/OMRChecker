# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import re
from typing import NoReturn

from jsonschema import validate
from jsonschema.exceptions import ValidationError
from rich.table import Table

from src.schemas import SCHEMA_JSONS, SCHEMA_VALIDATORS
from src.utils.exceptions import InputConfigurationError
from src.utils.logger import console, logger


class SchemaValidationError(InputConfigurationError):
    """A template, config or evaluation JSON does not match its schema."""

    def __init__(self, message: str, errors: list[tuple[str, str]]) -> None:
        super().__init__(message)
        self.errors = errors


def raise_schema_validation_error(
    message: str, rows: list[tuple[str, str]]
) -> NoReturn:
    errors = [(str(key), error_message) for key, error_message in rows]
    table = Table(show_lines=True)
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Error", style="magenta")
    for key, error_message in errors:
        table.add_row(key, error_message)
    console.print(table, justify="center")
    raise SchemaValidationError(message, errors) from None


def validate_evaluation_json(json_data, evaluation_path) -> None:
    logger.info(f"Loading evaluation.json: {evaluation_path}")
    try:
        validate(instance=json_data, schema=SCHEMA_JSONS["evaluation"])
    except ValidationError as _err:
        rows: list[tuple[str, str]] = []

        errors = sorted(
            SCHEMA_VALIDATORS["evaluation"].iter_errors(json_data),
            key=lambda e: e.path,
        )
        for error in errors:
            key, validator, msg = parse_validation_error(error)
            if validator == "required":
                required_property = re.findall(r"'(.*?)'", msg)[0]
                rows.append(
                    (
                        f"{key}.{required_property}",
                        msg + ". Make sure the spelling of the key is correct",
                    )
                )
            else:
                if (
                    key in {"outputs_configuration", "marking_schemes"}
                    and len(error.path) > 1
                ):
                    path = ".".join(list(map(str, error.path)))
                    key = path
                    if "color" in path and validator == "oneOf":
                        color = re.findall(r"'(.*?)'", msg)[0]
                        msg = f"{color} is not a valid color."

                rows.append((key, msg))
        msg = f"Provided Evaluation JSON is Invalid: '{evaluation_path}'"
        raise_schema_validation_error(msg, rows)


def collect_template_schema_issues(json_data) -> list[tuple[str, str]]:
    """Return structured (path, message) issues without raising or printing."""
    try:
        validate(instance=json_data, schema=SCHEMA_JSONS["template"])
    except ValidationError:
        rows: list[tuple[str, str]] = []
        errors = sorted(
            SCHEMA_VALIDATORS["template"].iter_errors(json_data),
            key=lambda e: e.path,
        )
        min_path_length = 2
        for error in errors:
            key, validator, msg = parse_validation_error(error)

            # Print preProcessor name in case of options error
            if key == "preProcessors" and len(error.path) > min_path_length:
                pre_processor_json = json_data["preProcessors"][error.path[1]]
                pre_processor_name = pre_processor_json.get("name", "UNKNOWN")
                pre_processor_key = error.path[2]
                key = f"{key}.{pre_processor_name}.{pre_processor_key}"
            elif validator == "required":
                required_property = re.findall(r"'(.*?)'", msg)[0]
                key = f"{key}.{required_property}"
                msg = (
                    f"{msg}. Check for spelling errors and make sure it is in camelCase"
                )
            rows.append((key, msg))
        return rows
    return []


def validate_template_json(json_data, template_path) -> None:
    logger.info(f"Loading template.json: {template_path}")
    rows = collect_template_schema_issues(json_data)
    if rows:
        msg = f"Provided Template JSON is Invalid: '{template_path}'"
        raise_schema_validation_error(msg, rows)


def validate_config_json(json_data, config_path) -> None:
    logger.info(f"Loading config.json: {config_path}")
    try:
        validate(instance=json_data, schema=SCHEMA_JSONS["config"])
    except ValidationError as _err:
        rows: list[tuple[str, str]] = []
        errors = sorted(
            SCHEMA_VALIDATORS["config"].iter_errors(json_data),
            key=lambda e: e.path,
        )
        for error in errors:
            key, validator, msg = parse_validation_error(error)

            if validator == "required":
                required_property = re.findall(r"'(.*?)'", msg)[0]
                rows.append(
                    (
                        f"{key}.{required_property}",
                        f"{msg}. Check for spelling errors and make sure it is in camelCase",
                    )
                )
            else:
                rows.append((key, msg))
        msg = f"Provided config JSON is Invalid: '{config_path}'"
        raise_schema_validation_error(msg, rows)


def parse_validation_error(error) -> tuple[str, str, str]:
    return (
        (error.path[0] if len(error.path) > 0 else "$root"),
        error.validator,
        error.message,
    )
