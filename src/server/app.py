# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Thin HTTP adapter: one sheet per request through process_sheet, plus editor endpoints."""

from __future__ import annotations

import json
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Annotated, Any

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Response, UploadFile

from src.core.checked_sheet import apply_checked_watermark, draw_checked_images
from src.core.directory_runner import sheet_destination_for
from src.core.estimate_run import estimate_run
from src.core.metrics.registry import CONTENT_TYPE
from src.core.metrics.telemetry import DEFAULT_TELEMETRY
from src.core.process_sheet import open_processed_sheet
from src.core.sheet_diagnosis import build_timeout_diagnosis
from src.core.template_generator import generate_bubble_template_from_body
from src.core.template_preview import (
    draw_template_preview,
    get_template_layout,
    load_template,
)
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER
from src.processors.exceptions import SheetDetectionError
from src.schemas import SCHEMA_JSONS
from src.utils.constants import BUILTIN_BUBBLE_FIELD_TYPES
from src.utils.exceptions import InputConfigurationError
from src.utils.file import PathUtils
from src.utils.image import ImageReadError
from src.utils.logging_context import bind_logging_context
from src.utils.sheet_context import SheetTimeoutError
from src.utils.validations import SchemaValidationError

if TYPE_CHECKING:
    from collections.abc import Iterator

    from src.core.estimate_run import RunEstimate
    from src.core.processed_sheet import ProcessedSheet
    from src.core.sheet_result import SheetResult

DEFAULT_SHEET_TIMEOUT_SECONDS = 60.0
DEBUG_IMAGES_OFF = {"show_image_level": 0, "save_image_level": 0}
RESERVED_UPLOAD_NAMES = frozenset({"template.json", "config.json", "evaluation.json"})
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_FILES = 64
REFERENCE_MAX_BYTES = 512 * 1024
REFERENCE_MIN_SIDE = 16
REFERENCE_MAX_SIDE = 1080


def parse_json_upload(content: bytes, field_name: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise HTTPException(400, f"{field_name} is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise HTTPException(400, f"{field_name} must be a JSON object")
    return parsed


def prepare_server_config(config_bytes: bytes | None) -> dict[str, Any]:
    """Responses are JSON only, so debug image windows and stacks stay off."""
    config = (
        {} if config_bytes is None else parse_json_upload(config_bytes, "config_json")
    )
    config["outputs"] = {**config.get("outputs", {}), **DEBUG_IMAGES_OFF}
    return config


def validate_upload_name(upload: UploadFile) -> str:
    name = upload.filename or ""
    if not name or Path(name).name != name or name.startswith("."):
        raise HTTPException(400, f"Invalid upload file name: '{name}'")
    if name in RESERVED_UPLOAD_NAMES:
        raise HTTPException(400, f"Upload name '{name}' is reserved for a JSON part")
    return name


def read_upload_bytes(upload: UploadFile) -> bytes:
    content = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"Upload '{upload.filename or 'unnamed'}' exceeds "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB",
        )
    return content


def write_json_file(path: Path, content: dict[str, Any]) -> Path:
    path.write_text(json.dumps(content))
    return path


def write_template_request(
    work_dir: Path,
    template_json: UploadFile,
    config_json: UploadFile | None,
    uploads: list[UploadFile],
) -> tuple[Path, Path]:
    """Writes uploads beside template.json so template-relative asset paths resolve."""
    if len(uploads) > MAX_UPLOAD_FILES:
        raise HTTPException(
            413,
            f"Too many uploaded files: {len(uploads)} exceeds {MAX_UPLOAD_FILES}",
        )
    upload_names: set[str] = set()
    for upload in uploads:
        upload_name = validate_upload_name(upload)
        if upload_name in upload_names:
            raise HTTPException(400, f"Duplicate upload file name: '{upload_name}'")
        upload_names.add(upload_name)
        work_dir.joinpath(upload_name).write_bytes(read_upload_bytes(upload))
    template_path = write_json_file(
        work_dir / "template.json",
        parse_json_upload(read_upload_bytes(template_json), "template_json"),
    )
    config_path = write_json_file(
        work_dir / "config.json",
        prepare_server_config(config_json and read_upload_bytes(config_json)),
    )
    return template_path, config_path


def describe_input_error(error: Exception) -> str:
    if isinstance(error, SchemaValidationError):
        return "\n".join(
            [str(error), *(f"{key}: {message}" for key, message in error.errors)]
        )
    return str(error)


@contextmanager
def map_input_errors_to_http() -> Iterator[None]:
    try:
        yield
    except SheetTimeoutError as error:
        diagnosis = build_timeout_diagnosis(error)
        raise HTTPException(
            504,
            {"message": str(error), "diagnosis": diagnosis.to_json()},
        ) from error
    except SheetDetectionError as error:
        raise HTTPException(422, f"Sheet not detected: {error}") from error
    except (InputConfigurationError, ImageReadError, FileNotFoundError) as error:
        raise HTTPException(400, describe_input_error(error)) from error


def serialize_sheet_result(result: SheetResult) -> dict[str, Any]:
    # artifact_paths point into the request's temporary directory, gone after the response
    return {
        "file_id": result.file_id,
        "response": dict(result.response),
        "raw_response": dict(result.raw_response),
        "score": result.score,
        "is_multi_marked": result.is_multi_marked,
        "is_identifier_multi_marked": result.is_identifier_multi_marked,
        "error_code": result.error_code,
        "evaluation_meta": result.evaluation_meta,
        "diagnosis": (None if result.diagnosis is None else result.diagnosis.to_json()),
    }


def encode_checked_png(processed: ProcessedSheet) -> bytes | None:
    """PNG of the grayscale checked sheet the CLI saves, or None when undetected."""
    marked, _colored_marked = draw_checked_images(processed, "default")
    if marked is None:
        return None
    encoded_ok, encoded = cv2.imencode(
        ".png", apply_checked_watermark(marked, processed)
    )
    if not encoded_ok:
        msg = "Could not encode the checked sheet"
        raise RuntimeError(msg)
    return encoded.tobytes()


def checked_sheet_response(
    processed: ProcessedSheet, include_marked_image: str
) -> dict[str, Any] | Response:
    payload = serialize_sheet_result(processed.result)
    if include_marked_image.lower() != "true":
        return payload
    return multipart_checked_response(payload, encode_checked_png(processed))


def multipart_checked_response(result: dict[str, Any], png: bytes | None) -> Response:
    boundary = f"omr{uuid.uuid4().hex}"
    chunks = [
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="result"\r\n'
            "Content-Type: application/json\r\n\r\n"
        ).encode()
        + json.dumps(result).encode()
        + b"\r\n"
    ]
    if png is not None:
        chunks.append(
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="marked"; '
                'filename="marked.png"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode()
            + png
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    return Response(
        content=b"".join(chunks),
        media_type=f"multipart/form-data; boundary={boundary}",
    )


def serialize_run_estimate(run_estimate: RunEstimate) -> dict[str, Any]:
    return {
        **asdict(run_estimate),
        "total_seconds": run_estimate.total_seconds,
        "missing_modules": list(run_estimate.missing_modules),
    }


def validate_reference_upload(
    reference: UploadFile, relative_path: str
) -> dict[str, Any]:
    name = validate_upload_name(reference)
    if Path(relative_path).name != relative_path or relative_path.startswith("."):
        raise HTTPException(400, f"Invalid relative_path: '{relative_path}'")
    content = reference.file.read(REFERENCE_MAX_BYTES + 1)
    if not content:
        raise HTTPException(400, "Reference image is empty")
    if len(content) > REFERENCE_MAX_BYTES:
        raise HTTPException(400, "Reference image exceeds 512KB")
    decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise HTTPException(400, f"Unable to decode reference image '{name}'")
    height, width = decoded.shape[:2]
    if not (
        REFERENCE_MIN_SIDE <= width <= REFERENCE_MAX_SIDE
        and REFERENCE_MIN_SIDE <= height <= REFERENCE_MAX_SIDE
    ):
        raise HTTPException(
            400,
            f"Reference dimensions {width}x{height} outside "
            f"{REFERENCE_MIN_SIDE}-{REFERENCE_MAX_SIDE}px",
        )
    return {
        "relative_path": relative_path,
        "filename": name,
        "width": int(width),
        "height": int(height),
        "bytes": len(content),
    }


@dataclass(frozen=True)
class SheetUpload:
    image: UploadFile
    template_json: UploadFile
    config_json: UploadFile | None
    evaluation_json: UploadFile | None
    assets: list[UploadFile]
    include_marked_image: str


def run_uploaded_sheet(
    response: Response, upload: SheetUpload, sheet_timeout_seconds: float
) -> dict[str, Any] | Response:
    """Process one uploaded sheet, recording run metrics and a Server-Timing header."""
    image_name = validate_upload_name(upload.image)
    sheet_id = str(PathUtils.remove_non_utf_characters(image_name))
    request_id = uuid.uuid4().hex
    with bind_logging_context(sheet_id=sheet_id, request_id=request_id):
        DEFAULT_TELEMETRY.bind_run(request_id)
        return _run_uploaded_sheet_bound(
            response, upload, sheet_timeout_seconds, image_name, sheet_id
        )


def _run_uploaded_sheet_bound(
    response: Response,
    upload: SheetUpload,
    sheet_timeout_seconds: float,
    image_name: str,
    sheet_id: str,
) -> dict[str, Any] | Response:
    DEFAULT_TELEMETRY.mark_sheet_started(sheet_id=sheet_id)
    started_at = perf_counter()
    destination = "Errors"
    uploaded_at = started_at
    processed_at = started_at
    result: dict[str, Any] | Response = Response(status_code=500)
    try:
        with (
            tempfile.TemporaryDirectory(prefix="omr-sheet-") as work_dir_name,
            map_input_errors_to_http(),
        ):
            work_dir = Path(work_dir_name)
            template_path, config_path = write_template_request(
                work_dir,
                upload.template_json,
                upload.config_json,
                [upload.image, *upload.assets],
            )
            evaluation_path = upload.evaluation_json and write_json_file(
                work_dir / "evaluation.json",
                parse_json_upload(
                    read_upload_bytes(upload.evaluation_json), "evaluation_json"
                ),
            )
            uploaded_at = perf_counter()
            processed = open_processed_sheet(
                image=work_dir / image_name,
                template_json=template_path,
                config_json=config_path,
                evaluation_json=evaluation_path,
                output_dir=work_dir / "outputs",
                timeout_seconds=sheet_timeout_seconds,
            )
            processed_at = perf_counter()
            destination = sheet_destination_for(
                processed, processed.template.tuning_config
            )
            result = checked_sheet_response(processed, upload.include_marked_image)
    finally:
        DEFAULT_TELEMETRY.mark_sheet_finished(
            destination, perf_counter() - started_at, sheet_id=sheet_id
        )
    server_timing = _server_timing(started_at, uploaded_at, processed_at)
    if isinstance(result, Response):
        result.headers["Server-Timing"] = server_timing
    else:
        response.headers["Server-Timing"] = server_timing
    return result


def _server_timing(started_at: float, uploaded_at: float, processed_at: float) -> str:
    milliseconds = 1000
    return ", ".join(
        [
            f"upload;dur={(uploaded_at - started_at) * milliseconds:.1f}",
            f"sheet;dur={(processed_at - uploaded_at) * milliseconds:.1f}",
            f"total;dur={(perf_counter() - started_at) * milliseconds:.1f}",
        ]
    )


def add_operations_routes(app: FastAPI) -> None:
    """Liveness, readiness and Prometheus metrics."""

    @app.get("/health")
    def get_health() -> dict[str, Any]:
        """Liveness: the process answers."""
        return {"status": "ok"}

    @app.get("/ready")
    def get_ready() -> dict[str, Any]:
        """Readiness: the schemas that every request needs are loaded."""
        if not SCHEMA_JSONS:
            raise HTTPException(status_code=503, detail="schemas are not loaded")
        return {"status": "ready"}

    @app.get("/metrics")
    def get_metrics() -> Response:
        """Prometheus text: sheets in flight, finished by destination, and durations."""
        return Response(DEFAULT_TELEMETRY.render_prometheus(), media_type=CONTENT_TYPE)


def create_app(
    sheet_timeout_seconds: float = DEFAULT_SHEET_TIMEOUT_SECONDS,
) -> FastAPI:
    app = FastAPI(title="OMRChecker", description="Process one OMR sheet per request")

    add_operations_routes(app)

    @app.post("/process-sheet", response_model=None)
    def process_uploaded_sheet(  # noqa: PLR0913
        response: Response,
        image: Annotated[UploadFile, File()],
        template_json: Annotated[UploadFile, File()],
        config_json: Annotated[UploadFile | None, File()] = None,
        evaluation_json: Annotated[UploadFile | None, File()] = None,
        assets: Annotated[list[UploadFile] | None, File()] = None,
        include_marked_image: Annotated[str, Form()] = "",
    ) -> dict[str, Any] | Response:
        """Assets travel with the template. `true` also returns the checked PNG."""
        return run_uploaded_sheet(
            response,
            SheetUpload(
                image=image,
                template_json=template_json,
                config_json=config_json,
                evaluation_json=evaluation_json,
                assets=assets or [],
                include_marked_image=include_marked_image,
            ),
            sheet_timeout_seconds,
        )

    @app.get("/template/schema")
    def get_template_schema() -> dict[str, Any]:
        return SCHEMA_JSONS["template"]

    @app.get("/template/editor-options")
    def get_template_editor_options() -> dict[str, Any]:
        """Editor choices sourced from the production registries."""
        return {
            "field_detection_types": FIELD_DETECTION_TYPES_IN_ORDER,
            "bubble_field_types": BUILTIN_BUBBLE_FIELD_TYPES,
        }

    @app.post("/template/layout")
    def get_uploaded_template_layout(
        template_json: Annotated[UploadFile, File()],
        config_json: Annotated[UploadFile | None, File()] = None,
        assets: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        """Validates a template as the CLI loads it; a 200 means it is safe to save."""
        with (
            tempfile.TemporaryDirectory(prefix="omr-template-") as work_dir_name,
            map_input_errors_to_http(),
        ):
            template_path, config_path = write_template_request(
                Path(work_dir_name), template_json, config_json, assets or []
            )
            return get_template_layout(load_template(template_path, config_path))

    @app.post("/template/estimate")
    def estimate_uploaded_template(
        template_json: Annotated[UploadFile, File()],
        sheet_count: Annotated[int, Form(ge=1)] = 1,
        config_json: Annotated[UploadFile | None, File()] = None,
        assets: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        """Estimate processing cost without reading a sheet image."""
        with (
            tempfile.TemporaryDirectory(prefix="omr-template-") as work_dir_name,
            map_input_errors_to_http(),
        ):
            template_path, config_path = write_template_request(
                Path(work_dir_name), template_json, config_json, assets or []
            )
            template = load_template(template_path, config_path)
            return serialize_run_estimate(estimate_run(template, sheet_count))

    @app.post("/template/preview")
    def draw_uploaded_template_preview(
        image: Annotated[UploadFile, File()],
        template_json: Annotated[UploadFile, File()],
        config_json: Annotated[UploadFile | None, File()] = None,
        assets: Annotated[list[UploadFile] | None, File()] = None,
    ) -> Response:
        """PNG of the layout drawn on the preprocessed sheet, as setLayout mode shows it."""
        started_at = perf_counter()
        with (
            tempfile.TemporaryDirectory(prefix="omr-template-") as work_dir_name,
            map_input_errors_to_http(),
        ):
            work_dir = Path(work_dir_name)
            template_path, config_path = write_template_request(
                work_dir, template_json, config_json, [image, *(assets or [])]
            )
            uploaded_at = perf_counter()
            template = load_template(template_path, config_path)
            template.reset_and_setup_for_directory(work_dir / "outputs")
            template_ready_at = perf_counter()
            preview = draw_template_preview(
                template, work_dir / validate_upload_name(image)
            )
            preview_ready_at = perf_counter()
        _is_encoded, png_bytes = cv2.imencode(".png", preview)
        encoded_at = perf_counter()
        milliseconds = 1000
        server_timing = ", ".join(
            [
                f"upload;dur={(uploaded_at - started_at) * milliseconds:.1f}",
                (
                    "template;dur="
                    f"{(template_ready_at - uploaded_at) * milliseconds:.1f}"
                ),
                (
                    "preview;dur="
                    f"{(preview_ready_at - template_ready_at) * milliseconds:.1f}"
                ),
                (f"encode;dur={(encoded_at - preview_ready_at) * milliseconds:.1f}"),
                f"total;dur={(encoded_at - started_at) * milliseconds:.1f}",
            ]
        )
        return Response(
            png_bytes.tobytes(),
            media_type="image/png",
            headers={"Server-Timing": server_timing},
        )

    @app.post("/template/generate")
    def generate_template(
        body: Annotated[dict[str, Any], Body()],
    ) -> dict[str, Any]:
        """Starter template from question count / bubble type."""
        with map_input_errors_to_http():
            return generate_bubble_template_from_body(body)

    @app.post("/template/attach-reference")
    def attach_reference_anchor(
        reference: Annotated[UploadFile, File()],
        relative_path: Annotated[str, Form()] = "omr_marker.jpg",
    ) -> dict[str, Any]:
        """Validate a CropOnMarkers reference/anchor image upload."""
        return validate_reference_upload(reference, relative_path)

    return app


app = create_app()
