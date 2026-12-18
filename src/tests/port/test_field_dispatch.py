# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Field-type dispatch: the port module, the field registry and the FieldBlock methods agree.

ts/fixtures/dispatch_cases.jsonl is generated from this module and replayed by the TS gate.
Regenerate with:
    uv run python -c "from src.tests.port.test_field_dispatch import write_fixture; write_fixture()"
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.algorithm.template.layout.field_block.base import FieldBlock
from src.algorithm.template.layout.field_block.dispatch import setup_method_name
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER
from src.tests.port.test_ts_port import TS_ROOT

if TYPE_CHECKING:
    from pathlib import Path

FIXTURE = TS_ROOT / "fixtures" / "dispatch_cases.jsonl"
UNSUPPORTED_TYPES = ("PHOTO_BLOB", "bubbles_threshold", "", "BUBBLES_BLOB")


def build_cases() -> list[str]:
    types = [*sorted(TemplateFileRunner.field_readers), *UNSUPPORTED_TYPES]
    lines = [
        json.dumps(
            {
                "function": "setup_method_name",
                "args": [detection_type],
                "result": setup_method_name(detection_type),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        for detection_type in types
    ]
    return sorted(set(lines))


def write_fixture(path: Path = FIXTURE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(build_cases()) + "\n", encoding="utf-8")


def test_every_registered_field_type_has_a_real_setup_method() -> None:
    for detection_type in TemplateFileRunner.field_readers:
        method_name = setup_method_name(detection_type)
        assert method_name, f"{detection_type} has no setup method"
        assert callable(getattr(FieldBlock, method_name, None)), method_name


def test_unsupported_types_map_to_empty_name() -> None:
    for detection_type in UNSUPPORTED_TYPES:
        assert setup_method_name(detection_type) == ""


def test_dispatch_types_match_field_detection_types() -> None:
    assert set(FIELD_DETECTION_TYPES_IN_ORDER) == set(TemplateFileRunner.field_readers)


def test_dispatch_fixture_matches_module() -> None:
    assert FIXTURE.read_text(encoding="utf-8").splitlines() == build_cases(), (
        "ts/fixtures/dispatch_cases.jsonl is stale; see module docstring"
    )
