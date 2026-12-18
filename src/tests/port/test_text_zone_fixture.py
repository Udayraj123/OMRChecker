# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Parity gate for the scan zone of OCR and barcode field blocks (ShapeUtils.compute_scan_zone_rectangle).
# Regenerate with: OMR_REGEN_PORT_FIXTURES=1 uv run pytest src/tests/port/test_text_zone_fixture.py

import json
import os
from pathlib import Path

from src.utils.shapes import ShapeUtils

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "ts" / "fixtures" / "text_zone_cases.json"
TEMPLATES = [
    "samples/experimental/5-ocr/template.json",
    "samples/experimental/6-qrcode/template.json",
]
TEXT_TYPES = ("OCR", "BARCODE_QR")


def _build_cases() -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    for relative in TEMPLATES:
        template = json.loads((REPO_ROOT / relative).read_text(encoding="utf-8"))
        for name, block in template["fieldBlocks"].items():
            if block["fieldDetectionType"] not in TEXT_TYPES:
                continue
            zone_description = {
                "origin": block["origin"],
                "label": name,
                **block["scanZone"],
            }
            rectangle = ShapeUtils.compute_scan_zone_rectangle(
                zone_description, include_margins=True
            )
            cases.append(
                {
                    "template": relative,
                    "block": name,
                    "label": block["fieldLabels"][0],
                    "detectionType": block["fieldDetectionType"],
                    "origin": block["origin"],
                    "scanZone": block["scanZone"],
                    "rectangle": rectangle,
                }
            )
    return cases


def test_committed_fixture_matches_python() -> None:
    document = {"cases": _build_cases()}
    if os.environ.get("OMR_REGEN_PORT_FIXTURES") == "1":
        FIXTURE.write_text(
            json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert committed == document
