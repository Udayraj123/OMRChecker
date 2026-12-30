# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
"""Pyodide runtime API: activate the pyodide profile, run sheets / entry, export CSV."""

from __future__ import annotations

import base64
import csv
import io
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

# Keep in sync with CHECKED_PNG_MAX_DEFAULT in runtime_config.mjs.
CHECKED_PNG_MAX_DEFAULT = 1


def activate_pyodide_runtime() -> None:
    """Mark this interpreter as the Pyodide host before importing ``src``."""
    os.environ.setdefault("OMR_CHECKER_RUNTIME", "pyodide")
    os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")
    os.environ.setdefault("MPLBACKEND", "Agg")


def install_stubs() -> None:
    """Backward-compatible alias: profile activation replaces import-time stubs."""
    activate_pyodide_runtime()


def quiet_logs(level: int = logging.WARNING) -> None:
    logging.disable(level)


def capabilities() -> dict[str, Any]:
    """Report runtime capabilities from the shared Python profile."""
    activate_pyodide_runtime()
    _ensure_src_path_only()
    import cv2
    import numpy as np

    from src.utils.runtime_profile import (
        RuntimeKind,
        capabilities_for,
        get_runtime_capabilities,
        set_runtime_capabilities_override,
    )

    # Force the pyodide table even if detection saw container env first.
    caps = capabilities_for(RuntimeKind.PYODIDE)
    set_runtime_capabilities_override(caps)
    live = get_runtime_capabilities()
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "profile": live.to_dict(),
        "supported": {
            "bubbles": True,
            "crop_page": True,
            "crop_on_markers": True,
            "gaussian_blur": True,
            "contrast": True,
            "levels": True,
            "median_blur": True,
            "auto_rotate": True,
            "feature_based_alignment": live.supports_feature_based_alignment,
            "evaluation_scoring": True,
            "checked_png": True,
            "directory_run": True,
            "entry_run": True,
            "pdf": live.supports_pdf,
            "barcode_qr": live.supports_barcode,
            "ocr": live.supports_ocr,
            "gui_debug_windows": live.supports_gui_windows,
            "share_gif": live.supports_share_gif,
            "set_layout_roi": live.supports_set_layout_roi,
        },
    }


def _ensure_src_path_only() -> None:
    # Used when repo_root is not yet known (capabilities probe).
    activate_pyodide_runtime()


def _ensure_src_path(repo_root: str) -> None:
    activate_pyodide_runtime()
    from src.utils.runtime_profile import (
        RuntimeKind,
        capabilities_for,
        set_runtime_capabilities_override,
    )

    set_runtime_capabilities_override(capabilities_for(RuntimeKind.PYODIDE))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def _sheet_to_dict(result) -> dict[str, Any]:
    return {
        "file_id": result.file_id,
        "score": result.score,
        "response": dict(result.response),
        "raw_response": dict(result.raw_response),
        "error_code": result.error_code,
        "is_multi_marked": bool(result.is_multi_marked),
        "is_identifier_multi_marked": bool(
            getattr(result, "is_identifier_multi_marked", False)
        ),
        "evaluation_meta": result.evaluation_meta,
        "artifact_paths": dict(result.artifact_paths or {}),
    }


def _encode_checked_png(processed) -> str | None:
    import cv2

    from src.core.checked_sheet import apply_checked_watermark, draw_checked_images

    gray, _colored = draw_checked_images(processed, "default")
    if gray is None:
        return None
    marked = apply_checked_watermark(gray, processed)
    ok, buf = cv2.imencode(".png", marked)
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_image_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _find_first_checked_image(output_dir: Path) -> Path | None:
    """Prefer CheckedOMRs / marked outputs written by directory_runner."""
    patterns = ("*.png", "*.jpg", "*.jpeg")
    preferred_dirs = ("CheckedOMRs", "checked", "Marked", "marked")
    candidates: list[Path] = []
    for name in preferred_dirs:
        for pattern in patterns:
            candidates.extend(output_dir.rglob(f"{name}/**/{pattern}"))
            candidates.extend(output_dir.rglob(f"**/{name}/{pattern}"))
    if not candidates:
        for pattern in patterns:
            candidates.extend(output_dir.rglob(pattern))
    # Prefer files that look like checked/marked sheets.
    ranked = sorted(
        candidates,
        key=lambda path: (
            0
            if any(
                token in path.as_posix() for token in ("Checked", "checked", "Marked")
            )
            else 1,
            len(path.as_posix()),
            path.as_posix(),
        ),
    )
    return ranked[0] if ranked else None


def run_sheet(  # noqa: PLR0913
    *,
    repo_root: str,
    image: str,
    template_json: str,
    config_json: str | None = None,
    evaluation_json: str | None = None,
    output_dir: str = "/tmp/omr_out",
    output_mode: str = "default",
    include_checked_png: bool = False,
) -> dict[str, Any]:
    """Run process_sheet for one image; optionally attach a checked PNG (base64)."""
    _ensure_src_path(repo_root)
    from src.core.process_sheet import process_sheet_from_paths

    started = time.perf_counter()
    processed = process_sheet_from_paths(
        image=image,
        template_json=template_json,
        config_json=config_json,
        evaluation_json=evaluation_json,
        output_dir=output_dir,
        output_mode=output_mode,
    )
    process_ms = (time.perf_counter() - started) * 1000.0
    out = _sheet_to_dict(processed.result)
    out["timing_ms"] = {"process_sheet": round(process_ms, 1)}
    if include_checked_png:
        encode_started = time.perf_counter()
        out["checked_png_base64"] = _encode_checked_png(processed)
        out["timing_ms"]["encode_checked_png"] = round(
            (time.perf_counter() - encode_started) * 1000.0, 1
        )
    out["timing_ms"]["total"] = round((time.perf_counter() - started) * 1000.0, 1)
    return out


def run_entry(
    *,
    repo_root: str,
    input_dir: str,
    output_dir: str = "/tmp/omr_entry_out",
    output_mode: str = "default",
    include_checked_png: bool = False,
) -> dict[str, Any]:
    """Run the real ``entry_point`` tree walk (CSV + artifacts via directory_runner)."""
    _ensure_src_path(repo_root)
    from src.entry import entry_point

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    entry_point(
        Path(input_dir),
        {
            "debug": False,
            "input_paths": [input_dir],
            "output_dir": str(out_path),
            "setLayout": False,
            "outputMode": output_mode,
        },
    )
    entry_ms = (time.perf_counter() - started) * 1000.0
    results_csv = _read_first_results_csv(out_path)
    payload: dict[str, Any] = {
        "input_dir": input_dir,
        "output_dir": str(out_path),
        "results_csv": results_csv,
        "csv_paths": [str(path) for path in out_path.rglob("Results*.csv")],
        "timing_ms": {"entry_point": round(entry_ms, 1)},
    }
    if include_checked_png:
        encode_started = time.perf_counter()
        checked = _find_first_checked_image(out_path)
        if checked is not None:
            payload["first_checked_png_base64"] = _encode_image_file(checked)
            payload["first_checked_image_path"] = str(checked)
        payload["timing_ms"]["encode_checked_png"] = round(
            (time.perf_counter() - encode_started) * 1000.0, 1
        )
    payload["timing_ms"]["total"] = round((time.perf_counter() - started) * 1000.0, 1)
    return payload


def _read_first_results_csv(output_dir: Path) -> str | None:
    candidates = sorted(output_dir.rglob("Results*.csv"))
    if not candidates:
        # directory_handler may write Results.csv under Results/
        candidates = sorted(output_dir.rglob("*.csv"))
        candidates = [
            p for p in candidates if "Results" in p.name or "Results" in str(p)
        ]
    if not candidates:
        return None
    return candidates[0].read_text(encoding="utf-8")


def discover_sheet_images(sample_dir: str) -> list[str]:
    """List OMR image paths under a sample directory (non-recursive per folder, recursive walk)."""
    from src.utils.folder_plan import omr_file_names

    root = Path(sample_dir)
    images: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        chosen = omr_file_names(list(filenames), include_pdf=False)
        # Skip common non-sheet assets that share image suffixes.
        skip_names = {
            "omr_marker.jpg",
            "reference.jpg",
            "reference.png",
            "alignment_image.png",
        }
        for name in chosen:
            if name in skip_names:
                continue
            images.append(str(Path(dirpath) / name))
    return sorted(images)


def _emit_progress(message: str) -> None:
    """Best-effort UI progress (browser registers ``omr_bridge.progress``)."""
    try:
        from omr_bridge import progress  # type: ignore[import-not-found]
    except ImportError:
        return
    progress(message)


def run_directory(  # noqa: PLR0913
    *,
    repo_root: str,
    sample_dir: str,
    output_dir: str = "/tmp/omr_dir_out",
    include_checked_png: bool = False,
    checked_png_max: int = CHECKED_PNG_MAX_DEFAULT,
    max_sheets: int | None = None,
) -> dict[str, Any]:
    """Process every sheet image under sample_dir using nearest template/config/evaluation.

    Prefer ``run_entry`` when the sample tree should use full CSV routing. This
    helper remains for single-template flat batches and checked-PNG capture.

    When ``include_checked_png`` is set, only the first ``checked_png_max``
    successful sheets get an encoded preview (default
    ``CHECKED_PNG_MAX_DEFAULT``) to keep large batches cheap.
    """
    _ensure_src_path(repo_root)
    sample_path = Path(sample_dir)
    template_json = _find_upwards(sample_path, "template.json")
    if template_json is None:
        msg = f"No template.json found at or above {sample_dir}"
        raise FileNotFoundError(msg)
    config_json = _find_upwards(sample_path, "config.json")
    evaluation_json = _find_upwards(sample_path, "evaluation.json")

    images = discover_sheet_images(sample_dir)
    if max_sheets is not None:
        images = images[:max_sheets]

    started = time.perf_counter()
    sheets: list[dict[str, Any]] = []
    png_budget = checked_png_max if include_checked_png else 0
    total = len(images)
    for index, image in enumerate(images, start=1):
        file_id = Path(image).name
        _emit_progress(f"Sheet {index}/{total}: {file_id}")
        want_png = png_budget > 0
        try:
            sheet = run_sheet(
                repo_root=repo_root,
                image=image,
                template_json=str(template_json),
                config_json=str(config_json) if config_json else None,
                evaluation_json=str(evaluation_json) if evaluation_json else None,
                output_dir=output_dir,
                include_checked_png=want_png,
            )
            if want_png and sheet.get("checked_png_base64"):
                png_budget -= 1
            sheets.append(sheet)
        except Exception as exc:  # noqa: BLE001 - batch continues
            sheets.append(
                {
                    "file_id": file_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "image": image,
                }
            )

    csv_text = results_csv_from_sheets(sheets)
    return {
        "sample_dir": sample_dir,
        "template_json": str(template_json),
        "config_json": str(config_json) if config_json else None,
        "evaluation_json": str(evaluation_json) if evaluation_json else None,
        "sheet_count": len(sheets),
        "sheets": sheets,
        "results_csv": csv_text,
        "timing_ms": {
            "directory_total": round((time.perf_counter() - started) * 1000.0, 1),
            "sheets": [
                {
                    "file_id": sheet.get("file_id"),
                    "timing_ms": sheet.get("timing_ms"),
                    "error": sheet.get("error"),
                }
                for sheet in sheets
            ],
        },
    }


def results_csv_from_sheets(sheets: list[dict[str, Any]]) -> str:
    """Build a Results-like CSV from run_sheet dicts (answer columns union)."""
    answer_keys: list[str] = []
    seen: set[str] = set()
    for sheet in sheets:
        response = sheet.get("response") or {}
        for key in response:
            if key not in seen:
                seen.add(key)
                answer_keys.append(key)

    header = ["file_id", "score", *answer_keys]
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_NONNUMERIC)
    writer.writerow(header)
    for sheet in sheets:
        if "error" in sheet and "response" not in sheet:
            writer.writerow([sheet.get("file_id", ""), "", *[""] * len(answer_keys)])
            continue
        response = sheet.get("response") or {}
        score = sheet.get("score")
        score_cell = "" if score is None else score
        writer.writerow(
            [
                sheet.get("file_id", ""),
                score_cell,
                *[response.get(key, "") for key in answer_keys],
            ]
        )
    return buf.getvalue()


def _find_upwards(start: Path, filename: str) -> Path | None:
    current = start if start.is_dir() else start.parent
    for _ in range(8):
        path = current / filename
        if path.is_file():
            return path
        if current.parent == current:
            break
        current = current.parent
    return None
