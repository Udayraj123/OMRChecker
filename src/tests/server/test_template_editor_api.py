# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.core.process_sheet import process_sheet
from src.core.template_preview import (
    draw_template_preview,
    get_template_layout,
    load_template,
)
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER
from src.schemas import SCHEMA_JSONS
from src.server.app import create_app
from src.utils.constants import BUILTIN_BUBBLE_FIELD_TYPES

MARKER_DIR = Path("samples/2-omr-marker")
MARKER_IMAGE = MARKER_DIR / "ScanBatch1" / "camscanner-1.jpg"
MARKER_ASSETS = [MARKER_DIR / "reference.jpg", MARKER_DIR / "omr_marker.jpg"]


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def build_upload(path: Path, field_name: str) -> tuple:
    return (field_name, (path.name, path.read_bytes()))


def build_template_uploads(template: dict | None = None) -> list:
    template_bytes = (
        (MARKER_DIR / "template.json").read_bytes()
        if template is None
        else json.dumps(template).encode()
    )
    return [
        ("template_json", ("template.json", template_bytes)),
        build_upload(MARKER_DIR / "config.json", "config_json"),
        *(build_upload(asset, "assets") for asset in MARKER_ASSETS),
    ]


def read_marker_template() -> dict:
    return json.loads((MARKER_DIR / "template.json").read_text())


def test_schema_endpoint_serves_the_production_template_schema(
    client: TestClient,
) -> None:
    response = client.get("/template/schema")

    assert response.status_code == 200
    assert response.json() == json.loads(json.dumps(SCHEMA_JSONS["template"]))


def test_editor_options_come_from_production_registries(client: TestClient) -> None:
    response = client.get("/template/editor-options")

    assert response.status_code == 200
    assert response.json() == {
        "field_detection_types": FIELD_DETECTION_TYPES_IN_ORDER,
        "bubble_field_types": BUILTIN_BUBBLE_FIELD_TYPES,
    }


def test_layout_matches_the_pipeline_geometry(client: TestClient) -> None:
    response = client.post("/template/layout", files=build_template_uploads())

    assert response.status_code == 200, response.text
    expected = get_template_layout(
        load_template(MARKER_DIR / "template.json", MARKER_DIR / "config.json")
    )
    layout = response.json()
    assert layout == expected
    assert layout["template_dimensions"] == [1846, 1500]
    scan_boxes = [
        scan_box
        for field_block in layout["field_blocks"]
        for field in field_block["fields"]
        for scan_box in field["scan_boxes"]
    ]
    assert scan_boxes
    assert all(scan_box["dimensions"] == [40, 40] for scan_box in scan_boxes)


def test_estimate_reports_template_cost_for_sheet_count(client: TestClient) -> None:
    response = client.post(
        "/template/estimate",
        files=build_template_uploads(),
        data={"sheet_count": "5"},
    )

    assert response.status_code == 200, response.text
    estimate = response.json()
    assert estimate["sheet_count"] == 5
    assert estimate["seconds_per_sheet"] > 0
    assert estimate["total_seconds"] == pytest.approx(
        estimate["warmup_seconds"] + 5 * estimate["seconds_per_sheet"]
    )
    assert estimate["missing_modules"] == []
    assert (
        sum(
            field_type["field_count"] for field_type in estimate["field_type_estimates"]
        )
        > 0
    )


def test_estimate_rejects_non_positive_sheet_count(client: TestClient) -> None:
    response = client.post(
        "/template/estimate",
        files=build_template_uploads(),
        data={"sheet_count": "0"},
    )

    assert response.status_code == 422


def test_template_accepted_by_layout_runs_through_process_sheet(
    client: TestClient, tmp_path: Path
) -> None:
    template = read_marker_template()
    template["fieldBlocks"]["Medium"]["origin"] = [202, 217]
    assert client.post(
        "/template/layout", files=build_template_uploads(template)
    ).is_success

    saved_dir = tmp_path / "saved"
    saved_dir.mkdir()
    for asset in [*MARKER_ASSETS, MARKER_DIR / "config.json"]:
        saved_dir.joinpath(asset.name).write_bytes(asset.read_bytes())
    saved_dir.joinpath("template.json").write_text(json.dumps(template))
    result = process_sheet(
        image=MARKER_IMAGE,
        template_json=saved_dir / "template.json",
        config_json=saved_dir / "config.json",
        output_dir=tmp_path / "outputs",
    )

    original_result = process_sheet(
        image=MARKER_IMAGE,
        template_json=MARKER_DIR / "template.json",
        config_json=MARKER_DIR / "config.json",
        output_dir=tmp_path / "original-outputs",
    )
    assert result.error_code is None
    assert set(result.response) == set(original_result.response)


def test_layout_reports_schema_errors_by_key(client: TestClient) -> None:
    template = read_marker_template()
    template["fieldBlocks"]["Medium"]["origin"] = "top-left"

    response = client.post("/template/layout", files=build_template_uploads(template))

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "Template JSON is Invalid" in detail
    assert "fieldBlocks" in detail
    assert "top-left" in detail


def test_layout_reports_fields_outside_the_page(client: TestClient) -> None:
    template = read_marker_template()
    template["fieldBlocks"]["Medium"]["origin"] = [1840, 215]

    response = client.post("/template/layout", files=build_template_uploads(template))

    assert response.status_code == 400
    assert "Medium" in response.json()["detail"]


def test_layout_needs_the_template_assets(client: TestClient) -> None:
    uploads = [
        upload
        for upload in build_template_uploads()
        if upload[1][0] != "omr_marker.jpg"
    ]

    response = client.post("/template/layout", files=uploads)

    assert response.status_code == 400
    assert "omr_marker.jpg" in response.json()["detail"]


def test_preview_draws_the_layout_on_the_preprocessed_sheet(
    client: TestClient,
) -> None:
    response = client.post(
        "/template/preview",
        files=[build_upload(MARKER_IMAGE, "image"), *build_template_uploads()],
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    server_timing = response.headers["server-timing"]
    assert [metric.split(";")[0] for metric in server_timing.split(", ")] == [
        "upload",
        "template",
        "preview",
        "encode",
        "total",
    ]
    preview = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_UNCHANGED
    )
    expected = draw_template_preview(
        load_template(MARKER_DIR / "template.json", MARKER_DIR / "config.json"),
        MARKER_IMAGE,
    )
    assert preview is not None
    assert preview.shape == expected.shape
    assert np.array_equal(preview, expected)


def test_preview_of_an_undetected_sheet_is_unprocessable(
    client: TestClient, tmp_path: Path
) -> None:
    blank_image = tmp_path / "blank.png"
    cv2.imwrite(str(blank_image), np.full((800, 600), 255, dtype=np.uint8))

    response = client.post(
        "/template/preview",
        files=[build_upload(blank_image, "image"), *build_template_uploads()],
    )

    assert response.status_code == 422
    assert "not detected" in response.json()["detail"]


def test_generate_template_endpoint(client: TestClient) -> None:
    response = client.post(
        "/template/generate",
        json={
            "questionCount": 12,
            "questionsPerColumn": 6,
            "bubbleFieldType": "QTYPE_MCQ4",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["fieldBlocks"]) == 2
    assert sum(len(b["fieldLabels"]) for b in body["fieldBlocks"].values()) == 12


def test_attach_reference_endpoint(client: TestClient) -> None:
    marker = MARKER_DIR / "omr_marker.jpg"
    response = client.post(
        "/template/attach-reference",
        files={"reference": (marker.name, marker.read_bytes(), "image/jpeg")},
        data={"relative_path": "omr_marker.jpg"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["relative_path"] == "omr_marker.jpg"
    assert body["width"] > 0
    assert body["height"] > 0
