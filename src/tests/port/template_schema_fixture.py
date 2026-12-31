# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Template variants with the production verdict; the TS validator must agree.

Each case stores the raw user template. `python_valid` is the verdict of production
`open_template_with_defaults`: defaults are merged first, then the merged template is
validated against the template schema (Draft 2020-12).
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from src.schemas.defaults import TEMPLATE_DEFAULTS
from src.schemas.template_schema import TEMPLATE_SCHEMA
from src.utils.parsing import OVERRIDE_MERGER

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_TEMPLATE = REPO_ROOT / "samples" / "1-mobile-camera" / "template.json"
FIXTURE = REPO_ROOT / "ts" / "fixtures" / "template_schema_cases.json"


def _sample_template() -> dict[str, Any]:
    return json.loads(SAMPLE_TEMPLATE.read_text(encoding="utf-8"))


def _edited(edit: Any) -> dict[str, Any]:  # noqa: ANN401 - callable that mutates a dict
    template = _sample_template()
    edit(template)
    return template


def _mutations() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("sample 1 as shipped", _sample_template()),
        (
            "bubbleDimensions is a string",
            _edited(lambda t: t.update(bubbleDimensions="40x40")),
        ),
        ("templateDimensions missing", _edited(lambda t: t.pop("templateDimensions"))),
        ("unknown top-level key", _edited(lambda t: t.update(bogusKey=1))),
        (
            "zero bubble dimension",
            _edited(lambda t: t.update(bubbleDimensions=[40, 0])),
        ),
        (
            "origin missing",
            _edited(lambda t: t["fieldBlocks"]["Roll"].pop("origin")),
        ),
        (
            "origin with three values",
            _edited(lambda t: t["fieldBlocks"]["Roll"].update(origin=[1, 2, 3])),
        ),
        (
            "unknown detection type",
            _edited(
                lambda t: t["fieldBlocks"]["Roll"].update(fieldDetectionType="BOGUS")
            ),
        ),
        (
            "unknown preprocessor",
            _edited(lambda t: t["preProcessors"][0].update(name="Bogus")),
        ),
        (
            "empty fieldLabels",
            _edited(lambda t: t["fieldBlocks"]["Roll"].update(fieldLabels=[])),
        ),
        (
            "custom label is a number",
            _edited(lambda t: t["customLabels"].update(Roll=5)),
        ),
        (
            "malformed range label",
            _edited(lambda t: t["fieldBlocks"]["Roll"].update(fieldLabels=["roll.3"])),
        ),
        (
            "custom bubble type prefix",
            _edited(
                lambda t: t["customBubbleFieldTypes"].update(
                    BAD={"bubbleValues": ["A"], "direction": "vertical"}
                )
            ),
        ),
        (
            "negative bubblesGap",
            _edited(lambda t: t["fieldBlocks"]["Roll"].update(bubblesGap=-4)),
        ),
        (
            "defaulted emptyValue overridden with a number",
            _edited(lambda t: t.update(emptyValue=0)),
        ),
    ]


def cases() -> list[dict[str, Any]]:
    validator = Draft202012Validator(TEMPLATE_SCHEMA)
    result = []
    for name, template in _mutations():
        merged = OVERRIDE_MERGER.merge(deepcopy(TEMPLATE_DEFAULTS), deepcopy(template))
        result.append(
            {
                "name": name,
                "template": template,
                "python_valid": validator.is_valid(merged),
            }
        )
    return result


def write_fixture() -> None:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(cases(), indent=2, ensure_ascii=False) + "\n"
    FIXTURE.write_text(text, encoding="utf-8")
