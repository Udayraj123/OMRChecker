# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.core.process_sheet import process_sheet, process_sheet_from_paths
from src.entry import export_sheet_artifacts
from src.server import app as server_app_module
from src.server.app import create_app, prepare_server_config
from src.utils import constants

WEIGHTED_DIR = Path("samples/3-answer-key/weighted-answers")
WEIGHTED_IMAGE = WEIGHTED_DIR / "images" / "adrian_omr.png"
MARKER_DIR = Path("samples/2-omr-marker")
MARKER_IMAGE = MARKER_DIR / "ScanBatch1" / "camscanner-1.jpg"


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def build_upload(path: Path, field_name: str = "") -> tuple:
    return (field_name or path.name, (path.name, path.read_bytes()))


def post_sheet(client: TestClient, files: list, **kwargs):
    return client.post("/process-sheet", files=files, **kwargs)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_matches_direct_process_sheet(client: TestClient, tmp_path: Path) -> None:
    expected = process_sheet(
        image=WEIGHTED_IMAGE,
        template_json=WEIGHTED_DIR / "template.json",
        evaluation_json=WEIGHTED_DIR / "evaluation.json",
        output_dir=tmp_path,
    )

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            build_upload(WEIGHTED_DIR / "evaluation.json", "evaluation_json"),
        ],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["file_id"] == WEIGHTED_IMAGE.name
    assert body["response"] == dict(expected.response)
    assert body["score"] == expected.score
    assert body["error_code"] is None
    assert body["diagnosis"] is None
    assert "artifact_paths" not in body
    assert response.headers["content-type"].startswith("application/json")


def _multipart_parts(response) -> dict[str, bytes]:
    media_type = response.headers["content-type"]
    boundary = media_type.split("boundary=", 1)[1].strip().strip('"')
    marker = b"--" + boundary.encode()
    parts: dict[str, bytes] = {}
    for chunk in response.content.split(marker)[1:]:
        if chunk.startswith(b"--"):
            continue
        header_blob, body = chunk.split(b"\r\n\r\n", 1)
        headers = header_blob.decode()
        name = headers.split('name="', 1)[1].split('"', 1)[0]
        parts[name] = body.removesuffix(b"\r\n")
    return parts


def test_marked_image_matches_the_saved_checked_sheet(
    client: TestClient, tmp_path: Path
) -> None:
    processed = process_sheet_from_paths(
        image=WEIGHTED_IMAGE,
        template_json=WEIGHTED_DIR / "template.json",
        evaluation_json=WEIGHTED_DIR / "evaluation.json",
        output_dir=tmp_path,
    )
    export_sheet_artifacts(
        processed,
        WEIGHTED_IMAGE,
        processed.template.tuning_config,
        "default",
    )
    saved = cv2.imread(
        str(processed.template.get_save_marked_dir() / WEIGHTED_IMAGE.name),
        cv2.IMREAD_UNCHANGED,
    )

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            build_upload(WEIGHTED_DIR / "evaluation.json", "evaluation_json"),
        ],
        data={"include_marked_image": "true"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("multipart/form-data")
    parts = _multipart_parts(response)
    body = json.loads(parts["result"])
    assert body["response"] == dict(processed.result.response)
    assert body["score"] == processed.result.score
    assert "artifact_paths" not in body
    decoded = cv2.imdecode(
        np.frombuffer(parts["marked"], np.uint8), cv2.IMREAD_UNCHANGED
    )
    assert decoded is not None
    assert saved is not None
    assert decoded.shape == saved.shape
    assert np.array_equal(decoded, saved)


def test_undetected_marked_request_omits_the_image(
    client: TestClient, tmp_path: Path
) -> None:
    blank_image = tmp_path / "blank.png"
    cv2.imwrite(str(blank_image), np.full((800, 600), 255, dtype=np.uint8))

    response = post_sheet(
        client,
        [
            build_upload(blank_image, "image"),
            build_upload(MARKER_DIR / "template.json", "template_json"),
            build_upload(MARKER_DIR / "reference.jpg", "assets"),
            build_upload(MARKER_DIR / "omr_marker.jpg", "assets"),
        ],
        data={"include_marked_image": "true"},
    )

    assert response.status_code == 200, response.text
    parts = _multipart_parts(response)
    body = json.loads(parts["result"])
    assert body["error_code"] == constants.ERROR_CODES.NO_MARKER_ERR
    assert "marked" not in parts


def test_template_assets_are_uploaded_alongside(client: TestClient) -> None:
    response = post_sheet(
        client,
        [
            build_upload(MARKER_IMAGE, "image"),
            build_upload(MARKER_DIR / "template.json", "template_json"),
            build_upload(MARKER_DIR / "config.json", "config_json"),
            build_upload(MARKER_DIR / "reference.jpg", "assets"),
            build_upload(MARKER_DIR / "omr_marker.jpg", "assets"),
        ],
    )

    assert response.status_code == 200, response.text
    assert response.json()["error_code"] is None


def test_undetected_sheet_is_a_result_not_a_failure(
    client: TestClient, tmp_path: Path
) -> None:
    blank_image = tmp_path / "blank.png"
    cv2.imwrite(str(blank_image), np.full((800, 600), 255, dtype=np.uint8))

    response = post_sheet(
        client,
        [
            build_upload(blank_image, "image"),
            build_upload(MARKER_DIR / "template.json", "template_json"),
            build_upload(MARKER_DIR / "reference.jpg", "assets"),
            build_upload(MARKER_DIR / "omr_marker.jpg", "assets"),
        ],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error_code"] == constants.ERROR_CODES.NO_MARKER_ERR
    assert body["diagnosis"] == {
        "stage": "preprocess.CropOnMarkers",
        "code": "MARKER_NOT_FOUND",
        "message": "Error: No marker found in patch topLeftMarker",
        "suggested_actions": [
            "Set outputs.show_image_level to 4 to inspect marker matching",
            "Check the marker scanZone margins and uploaded reference image",
        ],
        "details": {
            "preprocessor": "CropOnMarkers",
            "marker_zone": "topLeftMarker",
        },
    }


def test_missing_template_asset_is_a_bad_request(client: TestClient) -> None:
    response = post_sheet(
        client,
        [
            build_upload(MARKER_IMAGE, "image"),
            build_upload(MARKER_DIR / "template.json", "template_json"),
            build_upload(MARKER_DIR / "reference.jpg", "assets"),
        ],
    )

    assert response.status_code == 400
    assert "omr_marker.jpg" in response.json()["detail"]


@pytest.mark.parametrize(
    ("template_bytes", "detail"),
    [(b"{not json", "template_json"), (b"{}", "template")],
)
def test_invalid_template_is_a_bad_request(
    client: TestClient, template_bytes: bytes, detail: str
) -> None:
    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            ("template_json", ("template.json", template_bytes)),
        ],
    )

    assert response.status_code == 400
    assert detail in response.json()["detail"]


def test_inconsistent_answer_key_is_a_bad_request(client: TestClient) -> None:
    evaluation = json.loads((WEIGHTED_DIR / "evaluation.json").read_text())
    evaluation["options"]["answers_in_order"] = evaluation["options"][
        "answers_in_order"
    ][:1]

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            ("evaluation_json", ("evaluation.json", json.dumps(evaluation).encode())),
        ],
    )

    assert response.status_code == 400
    assert "Unequal lengths" in response.json()["detail"]


def test_unreadable_image_returns_error_code(client: TestClient) -> None:
    """Corrupt bytes map to ErrorFiles-style NO_MARKER_ERR (#320), not a 500."""
    response = post_sheet(
        client,
        [
            ("image", ("sheet.png", b"not an image")),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
        ],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error_code"] == constants.ERROR_CODES.NO_MARKER_ERR
    assert body["response"] == {}
    assert body["diagnosis"]["stage"] == "io"
    assert body["diagnosis"]["code"] == "IMAGE_READ_FAILED"


def test_asset_names_cannot_escape_the_work_dir(client: TestClient) -> None:
    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            ("assets", ("../escape.jpg", b"x")),
        ],
    )

    assert response.status_code == 400
    assert "escape.jpg" in response.json()["detail"]


def test_duplicate_upload_names_cannot_overwrite_the_sheet(client: TestClient) -> None:
    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            ("assets", (WEIGHTED_IMAGE.name, b"replacement")),
        ],
    )

    assert response.status_code == 400
    assert (
        f"Duplicate upload file name: '{WEIGHTED_IMAGE.name}'"
        in response.json()["detail"]
    )


def test_oversized_upload_is_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    template_size = (WEIGHTED_DIR / "template.json").stat().st_size
    monkeypatch.setattr(server_app_module, "MAX_UPLOAD_BYTES", template_size)

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
        ],
    )

    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"]


def test_excessive_upload_count_is_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server_app_module, "MAX_UPLOAD_FILES", 1)

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
            ("assets", ("unused.txt", b"x")),
        ],
    )

    assert response.status_code == 413
    assert "Too many uploaded files" in response.json()["detail"]


def test_deadline_maps_to_gateway_timeout() -> None:
    client = TestClient(create_app(sheet_timeout_seconds=0))

    response = post_sheet(
        client,
        [
            build_upload(WEIGHTED_IMAGE, "image"),
            build_upload(WEIGHTED_DIR / "template.json", "template_json"),
        ],
    )

    assert response.status_code == 504
    assert response.json()["detail"]["diagnosis"]["stage"] == "processing"
    assert response.json()["detail"]["diagnosis"]["code"] == "PROCESSING_TIMEOUT"


def test_server_config_turns_off_debug_images() -> None:
    config = prepare_server_config(
        json.dumps(
            {
                "outputs": {"show_image_level": 6, "save_image_level": 2},
                "thresholding": {},
            }
        ).encode()
    )

    assert config["outputs"] == {"show_image_level": 0, "save_image_level": 0}
    assert config["thresholding"] == {}
    assert prepare_server_config(None) == {
        "outputs": {"show_image_level": 0, "save_image_level": 0}
    }
