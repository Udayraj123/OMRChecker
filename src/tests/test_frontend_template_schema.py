# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Keep the editor's committed schema copy in sync with SCHEMA_JSONS."""

from __future__ import annotations

import json
from pathlib import Path

from src.schemas import SCHEMA_JSONS

GENERATED_SCHEMA = Path("src/frontend/src/generated/template.schema.json")


def test_frontend_template_schema_matches_production() -> None:
    committed = json.loads(GENERATED_SCHEMA.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(SCHEMA_JSONS["template"]))
