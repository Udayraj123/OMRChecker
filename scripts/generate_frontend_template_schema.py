# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Write the production template JSON schema for the TypeScript editor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas import SCHEMA_JSONS

OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "frontend"
    / "src"
    / "generated"
    / "template.schema.json"
)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(SCHEMA_JSONS["template"], indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
