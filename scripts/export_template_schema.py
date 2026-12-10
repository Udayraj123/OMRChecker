# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Exports the production constants the TS port reads, as committed JSON.

Writes the template schema and template defaults (merged before validation, see
src/utils/parsing.py open_template_with_defaults), the thresholding config defaults, and the
builtin bubble field types, the matplotlib named colours (the config schema's colour enum), and the
editor's copy of the template schema. Usage (from repo root; PYTHONPATH=. lets
the script import src):
    PYTHONPATH=. uv run python scripts/export_template_schema.py          # write
    PYTHONPATH=. uv run python scripts/export_template_schema.py --check  # exit 1 when stale

npm run generate in ts/ runs the write mode first, so the committed JSON never drifts.

The Python schema in src/schemas/template_schema.py stays the source of truth.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

from src.schemas import SCHEMA_JSONS
from src.schemas.defaults import TEMPLATE_DEFAULTS
from src.schemas.defaults.config import CONFIG_DEFAULTS
from src.schemas.template_schema import TEMPLATE_SCHEMA
from src.utils.constants import BUILTIN_BUBBLE_FIELD_TYPES, MATPLOTLIB_COLORS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "ts" / "src" / "schemas" / "generated"
FRONTEND_SCHEMA = (
    REPO_ROOT / "src" / "frontend" / "src" / "generated" / "template.schema.json"
)
EXPORTS = {
    OUTPUT_DIR / "template_schema.json": TEMPLATE_SCHEMA,
    OUTPUT_DIR / "template_defaults.json": TEMPLATE_DEFAULTS,
    OUTPUT_DIR / "config_thresholding.json": CONFIG_DEFAULTS["thresholding"],
    OUTPUT_DIR / "bubble_field_types.json": BUILTIN_BUBBLE_FIELD_TYPES,
    OUTPUT_DIR / "matplotlib_named_colors.json": MATPLOTLIB_COLORS,
    FRONTEND_SCHEMA: SCHEMA_JSONS["template"],
}


def _plain(value: object) -> object:
    # Python 3.14's json writes DotMap (a Mapping, not a dict) as {}; convert it first.
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def export_text(document: object) -> str:
    return json.dumps(_plain(document), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    stale = []
    for output, document in EXPORTS.items():
        if "--check" in argv:
            current = (
                json.loads(output.read_text(encoding="utf-8"))
                if output.exists()
                else None
            )
            if current != json.loads(export_text(document)):
                stale.append(output)
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(export_text(document), encoding="utf-8")
        print(f"wrote {output}")
    if stale:
        print("stale: " + ", ".join(str(path) for path in stale))
        print("run scripts/export_template_schema.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
