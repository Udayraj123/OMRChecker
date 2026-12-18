# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from src.processors.constants import DOT_LINE_LAYOUT_ZONE_PRESETS
from src.schemas import SCHEMA_JSONS, SCHEMA_VALIDATORS
from src.schemas.defaults import TEMPLATE_DEFAULTS
from src.tests.test_samples.sample1.boilerplate import TEMPLATE_BOILERPLATE
from src.utils.parsing import OVERRIDE_MERGER

# Pre-existing failures, unchanged by the schema simplification
KNOWN_INVALID_SAMPLE_TEMPLATES = {
    "samples/experimental/3-feature-based-alignment/template_fb_align.json",
}
SAMPLE_TEMPLATE_PATHS = sorted(
    str(path) for path in Path("samples").glob("**/template*.json")
)
ZONE_DESCRIPTION = {
    "origin": [10, 10],
    "dimensions": [20, 20],
    "margins": {"top": 5, "right": 5, "bottom": 5, "left": 5},
}


def get_template_errors(template_json: dict) -> list[str]:
    merged_template = OVERRIDE_MERGER.merge(deepcopy(TEMPLATE_DEFAULTS), template_json)
    return [
        f"{list(error.absolute_path)}: {error.message}"
        for error in SCHEMA_VALIDATORS["template"].iter_errors(merged_template)
    ]


def build_template_with_pre_processor(name: str, options: dict) -> dict:
    return {
        **deepcopy(TEMPLATE_BOILERPLATE),
        "preProcessors": [{"name": name, "options": options}],
    }


def build_template_with_field_block(field_block: dict) -> dict:
    return {**deepcopy(TEMPLATE_BOILERPLATE), "fieldBlocks": {"block": field_block}}


@pytest.mark.parametrize("template_path", SAMPLE_TEMPLATE_PATHS)
def test_sample_templates_validate(template_path: str) -> None:
    errors = get_template_errors(json.loads(Path(template_path).read_text()))
    if template_path in KNOWN_INVALID_SAMPLE_TEMPLATES:
        assert errors, f"{template_path} is valid now; drop it from the known list"
    else:
        assert errors == []


def test_schemas_use_standard_defs_keyword() -> None:
    for schema_name, schema in SCHEMA_JSONS.items():
        serialized_schema = json.dumps(schema)
        assert '"$def"' not in serialized_schema, schema_name
        assert "#/$def/" not in serialized_schema, schema_name


@pytest.mark.parametrize("layout_type", list(DOT_LINE_LAYOUT_ZONE_PRESETS))
def test_every_dot_line_layout_accepts_its_named_zones(layout_type: str) -> None:
    options = {
        "type": layout_type,
        **dict.fromkeys(DOT_LINE_LAYOUT_ZONE_PRESETS[layout_type], ZONE_DESCRIPTION),
    }
    template = build_template_with_pre_processor("CropOnMarkers", options)
    assert get_template_errors(template) == []


def test_dot_line_layout_rejects_zones_of_another_layout() -> None:
    options = {
        "type": "TWO_LINES",
        "leftLine": ZONE_DESCRIPTION,
        "rightLine": ZONE_DESCRIPTION,
        "topLine": ZONE_DESCRIPTION,
    }
    template = build_template_with_pre_processor("CropOnMarkers", options)
    assert get_template_errors(template) != []


def test_crop_on_markers_defaults_processing_image_shape_to_template() -> None:
    options = {"type": "FOUR_DOTS", "scanZones": []}
    template = build_template_with_pre_processor("CropOnMarkers", options)
    assert get_template_errors(template) == []


def test_marker_zone_custom_options_accept_marker_blur_kernel() -> None:
    options = {
        "type": "FOUR_MARKERS",
        "referenceImage": "omr_marker.jpg",
        "markerDimensions": [40, 40],
        "topLeftMarker": {
            "origin": [10, 10],
            "margins": ZONE_DESCRIPTION["margins"],
            "customOptions": {"markerBlurKernel": [3, 3]},
        },
    }
    template = build_template_with_pre_processor("CropOnMarkers", options)
    assert get_template_errors(template) == []


@pytest.mark.parametrize(
    "bubble_field_type",
    ["QTYPE_MCQ4_RTL", "QTYPE_MCQ5_RTL"],
)
def test_rtl_builtin_bubble_field_types_validate(bubble_field_type: str) -> None:
    field_block = deepcopy(TEMPLATE_BOILERPLATE["fieldBlocks"]["MCQ_Block_1"])
    field_block["bubbleFieldType"] = bubble_field_type
    assert get_template_errors(build_template_with_field_block(field_block)) == []


@pytest.mark.parametrize("unused_key", ["bubbleValues", "direction"])
def test_bubbles_field_block_rejects_overridden_bubble_type_keys(
    unused_key: str,
) -> None:
    field_block = deepcopy(TEMPLATE_BOILERPLATE["fieldBlocks"]["MCQ_Block_1"])
    field_block[unused_key] = ["A"] if unused_key == "bubbleValues" else "vertical"
    assert get_template_errors(build_template_with_field_block(field_block)) != []


@pytest.mark.parametrize("field_detection_type", ["OCR", "BARCODE_QR"])
def test_text_field_block_requires_scan_zone(field_detection_type: str) -> None:
    field_block = {
        "fieldDetectionType": field_detection_type,
        "origin": [10, 10],
        "fieldLabels": ["name"],
    }
    assert get_template_errors(build_template_with_field_block(field_block)) != []


@pytest.mark.parametrize("field_detection_type", ["OCR", "BARCODE_QR"])
def test_text_field_block_rejects_bubble_field_type(field_detection_type: str) -> None:
    field_block = {
        "fieldDetectionType": field_detection_type,
        "origin": [10, 10],
        "fieldLabels": ["name"],
        "bubbleFieldType": "QTYPE_MCQ4",
        "scanZone": {
            "dimensions": [20, 20],
            "margins": ZONE_DESCRIPTION["margins"],
        },
    }
    assert get_template_errors(build_template_with_field_block(field_block)) != []


@pytest.mark.parametrize(
    "unimplemented_keys",
    [
        {"conditionalSets": []},
        {"sortFiles": {"enabled": False}},
        {"alignment": {"maxMatchCount": 5}},
        {"alignment": {"anchorWindowSize": [10, 10]}},
    ],
)
def test_template_rejects_unimplemented_keys(unimplemented_keys: dict) -> None:
    template = {**deepcopy(TEMPLATE_BOILERPLATE), **unimplemented_keys}
    assert get_template_errors(template) != []
