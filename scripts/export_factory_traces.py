# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Export gzipped run_events.ndjson for factory3d playground samples."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

# Headless by default: cv2 aborts on a missing display, and container mode skips
# interactive windows. Set before the pipeline imports cv2.
os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src import entry
from src.visualizers.bay_activity import write_bay_activity_host_bundle

REPO = Path(__file__).resolve().parents[1]
DOCS_SAMPLES = REPO / "docs" / "v2" / "samples"
FACTORY_TRACES = DOCS_SAMPLES / "factory"

# Optional keys: ``dummy_sheet_count`` recycles angle images into batch/sheet-NN.jpg
# (factory demo load only; does not modify the on-disk sample tree).
SAMPLES: list[dict[str, object]] = [
    {
        "id": "1-mobile-camera",
        "label": "1-mobile-camera (1 sheet)",
        "input": "samples/1-mobile-camera",
    },
    {
        # CropPage + CropOnMarkers (plus AutoRotate); 4 real sheets — plant default.
        "id": "experimental/7-auto-rotate/conditional-sets",
        "label": "conditional-sets (4 sheets, CropPage+CropOnMarkers)",
        "input": "samples/experimental/7-auto-rotate/conditional-sets",
    },
    {
        "id": "community/celin-mampilly",
        "label": "celin-mampilly (1 sheet)",
        "input": "samples/community/celin-mampilly",
    },
    {
        "id": "community/DomBrzezinski",
        "label": "DomBrzezinski (2 sheets)",
        "input": "samples/community/DomBrzezinski",
    },
    {
        "id": "community/UPSC-mock",
        "label": "UPSC-mock (3 sheets)",
        "input": "samples/community/UPSC-mock",
    },
    {
        "id": "community/UPSC-mock-9",
        "label": "UPSC-mock x9 dummy sheets",
        "input": "samples/community/UPSC-mock",
        "dummy_sheet_count": 9,
    },
    {
        "id": "community/EricSoOSU",
        "label": "EricSoOSU (1 sheet, RTL)",
        "input": "samples/community/EricSoOSU",
    },
]


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _count_images_in_dir(directory: Path) -> int:
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )


def _max_batch_sheet_count(root: Path) -> int:
    """Largest same-directory image batch (ignores a lone answer_key beside a subfolder)."""
    counts = [_count_images_in_dir(root)]
    counts.extend(
        _count_images_in_dir(path) for path in root.rglob("*") if path.is_dir()
    )
    return max(counts, default=0)


def _count_sheet_images(root: Path) -> int:
    return sum(
        1
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    )


def _write_events_config(dest: Path, *, sheet_count: int) -> None:
    config_path = dest / "config.json"
    config: dict[str, object] = {}
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            config = loaded
    outputs = config.setdefault("outputs", {})
    if not isinstance(outputs, dict):
        outputs = {}
        config["outputs"] = outputs
    outputs["save_run_events"] = True
    outputs["save_run_summary"] = True
    outputs["show_image_level"] = 0
    outputs["save_image_level"] = 0
    # Mid-debug thumbs for CropPage without raising global show_image_level.
    outputs["factory_preview_steps"] = {"CropPage": True}
    # Product default is still 1; factory multi-sheet traces opt into sheet
    # parallelism so in-flight / overlapping packets show up in the plant.
    processing = config.setdefault("processing", {})
    if not isinstance(processing, dict):
        processing = {}
        config["processing"] = processing
    if sheet_count > 1:
        processing["max_parallel_workers"] = min(4, sheet_count)
        processing["max_parallel_fields"] = 1
        # Meet on detect so the plant shows overlapping packets (crop finishes
        # at different times; detect+interpret alone is only a few ms).
        processing["rendezvous_at_detect"] = True
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _enable_events(src: Path, dest: Path, *, sheet_count: int) -> None:
    shutil.copytree(src, dest, dirs_exist_ok=True)
    _write_events_config(dest, sheet_count=sheet_count)


def _stage_dummy_sheet_batch(src: Path, dest: Path, *, dummy_sheet_count: int) -> int:
    """Template + answer key at root; recycled angles as batch/sheet-NN.jpg."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("template.json", "evaluation.json", "config.json", "answer_key.jpg"):
        path = src / name
        if path.exists():
            shutil.copy2(path, dest / name)
    angles = sorted((src / "scan-angles").glob("angle-*.jpg"))
    if not angles:
        msg = f"no angle-*.jpg under {src / 'scan-angles'}"
        raise FileNotFoundError(msg)
    batch = dest / "batch"
    batch.mkdir(parents=True, exist_ok=True)
    for index in range(dummy_sheet_count):
        shutil.copy2(angles[index % len(angles)], batch / f"sheet-{index + 1:02d}.jpg")
    _write_events_config(dest, sheet_count=dummy_sheet_count)
    return dummy_sheet_count


_PREVIEW_PATH_KEYS = ("preview_pre", "preview_post", "preview_sheet")
_PREVIEW_DIR_NAMES = (
    "FactoryPreprocessorPreviews",
    "FactoryCropPreviews",  # legacy name from CropPage-only emit
)


def _rewrite_preview_path(rel: object, url_prefix: str) -> object:
    if not isinstance(rel, str) or not rel or rel.startswith("samples/"):
        return rel
    return f"{url_prefix}/{rel}"


def _rewrite_preview_event_attrs(attrs: dict[str, object], url_prefix: str) -> None:
    for key in _PREVIEW_PATH_KEYS:
        if key not in attrs:
            continue
        rewritten = _rewrite_preview_path(attrs.get(key), url_prefix)
        if isinstance(rewritten, str) and rewritten:
            attrs[key] = rewritten
    steps = attrs.get("preview_steps")
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict) and "path" in step:
                rewritten = _rewrite_preview_path(step.get("path"), url_prefix)
                if isinstance(rewritten, str) and rewritten:
                    step["path"] = rewritten
    for legacy in ("crop_preview_pre", "crop_preview_post", "crop_preview_root"):
        attrs.pop(legacy, None)


def _relocate_preprocessor_previews(
    *,
    output_dir: Path,
    sample_key: str,
    ndjson_text: str,
) -> str:
    """Copy FactoryPreprocessorPreviews into docs assets; rewrite attrs to URLs."""
    preview_roots: list[Path] = []
    for name in _PREVIEW_DIR_NAMES:
        preview_roots.extend(output_dir.rglob(name))
    if not preview_roots:
        return ndjson_text
    assets_root = FACTORY_TRACES / "assets" / "previews" / sample_key
    if assets_root.exists():
        shutil.rmtree(assets_root)
    assets_root.parent.mkdir(parents=True, exist_ok=True)
    # Prefer the largest preview tree when nested outputs exist.
    source = max(
        preview_roots,
        key=lambda path: sum(1 for _ in path.rglob("*.jpg")),
    )
    shutil.copytree(source, assets_root)
    url_prefix = f"samples/factory/assets/previews/{sample_key}"
    rewritten: list[str] = []
    for line in ndjson_text.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        attrs = event.get("attrs")
        if isinstance(attrs, dict):
            _rewrite_preview_event_attrs(attrs, url_prefix)
        rewritten.append(json.dumps(event, separators=(",", ":")))
    return "\n".join(rewritten) + "\n"


def export_one(sample: dict[str, object], work: Path) -> dict[str, object]:
    sample_id = str(sample["id"])
    label = str(sample["label"])
    sample_key = sample_id.replace("/", "__")
    src = REPO / str(sample["input"])
    input_dir = work / "input" / sample_key
    output_dir = work / "output" / sample_key
    dummy_count = sample.get("dummy_sheet_count")
    if isinstance(dummy_count, int) and dummy_count > 0:
        sheet_count = _stage_dummy_sheet_batch(
            src, input_dir, dummy_sheet_count=dummy_count
        )
    else:
        sheet_count = _max_batch_sheet_count(src)
        _enable_events(src, input_dir, sheet_count=sheet_count)
    entry.entry_point(
        input_dir,
        {
            "debug": False,
            "outputMode": "default",
            "setLayout": False,
            "output_dir": str(output_dir),
        },
    )
    traces = list(output_dir.rglob("run_events.ndjson"))
    if not traces:
        msg = f"no run_events.ndjson for {sample_id}"
        raise FileNotFoundError(msg)
    # Prefer the largest batch when a tree writes more than one run_events file.
    ndjson_path = max(
        traces,
        key=lambda path: sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ),
    )
    dest = FACTORY_TRACES / f"{sample_key}.ndjson.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    relocated = _relocate_preprocessor_previews(
        output_dir=output_dir,
        sample_key=sample_key,
        ndjson_text=ndjson_path.read_text(encoding="utf-8"),
    )
    dest.write_bytes(gzip.compress(relocated.encode("utf-8"), mtime=0))
    line_count = len([line for line in relocated.splitlines() if line.strip()])
    return {
        "id": sample_id,
        "label": label,
        "file": dest.name,
        "events": line_count,
        "relative": f"samples/factory/{dest.name}",
    }


def write_catalog(entries: list[dict[str, object]]) -> Path:
    # Prefer CropPage+CropOnMarkers with 3+ sheets so both crop bays light up.
    preferred = "experimental/7-auto-rotate/conditional-sets"
    ids = {str(entry["id"]) for entry in entries}
    default = preferred if preferred in ids else (entries[0]["id"] if entries else "")
    catalog = {
        "default": default,
        "samples": entries,
        "bay_activity_host": "bay_activity_host.json",
    }
    path = FACTORY_TRACES / "catalog.json"
    path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    FACTORY_TRACES.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="omr-factory-traces-") as tmp:
        work = Path(tmp)
        entries.extend(export_one(sample, work) for sample in SAMPLES)
    write_catalog(entries)
    host_path = write_bay_activity_host_bundle(
        FACTORY_TRACES / "bay_activity_host.json"
    )
    print(
        json.dumps({"catalog": entries, "bay_activity_host": str(host_path)}, indent=2)
    )


if __name__ == "__main__":
    main()
