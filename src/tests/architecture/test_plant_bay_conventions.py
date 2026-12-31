# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""The plant's bay ids agree across Python, the TypeScript app and exported traces."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.core.run_log.events import read_run_events
from src.core.run_log.plant_bays import (
    COLLECTOR_BAY,
    COPY_ADVANCE_JUNCTION,
    KIND_TRACK_IDS,
    SPLIT_BAY,
    SPLIT_COPY_JUNCTION,
    plant_bay_host_rules,
)

REPO = Path(__file__).resolve().parents[3]
APP_SRC = REPO / "docs" / "v2" / "factory3d-app" / "src"
SAMPLES = sorted((REPO / "docs" / "v2" / "samples" / "factory").glob("*.ndjson.gz"))
# Files that may spell a kind-bay id: the definition and theme/colour tables.
BAY_LITERAL_ALLOWED = {"plantBays.ts", "plantTheme.ts", "bays.ts"}
STATIONS = frozenset(plant_bay_host_rules()["stations"])  # type: ignore[arg-type]


def _ts_const(source: str, name: str) -> str:
    match = re.search(rf'export const {name} = "([^"]+)"', source)
    assert match, name
    return match.group(1)


def test_ts_bay_constants_match_python() -> None:
    source = (APP_SRC / "domain" / "plantBays.ts").read_text(encoding="utf-8")
    ts_tracks = [
        _ts_const(source, name)
        for name in (
            "BUBBLES_DETECT_BAY",
            "BUBBLES_INTERPRET_BAY",
            "OCR_BAY",
            "BARCODE_BAY",
        )
    ]
    assert ts_tracks == list(KIND_TRACK_IDS)
    stage = dict(re.findall(r'^\s+(\w+): "([^"]+)",$', source, flags=re.MULTILINE))
    assert stage["split"] == SPLIT_BAY
    assert _ts_const(source, "COPY_ADVANCE_JUNCTION") == COPY_ADVANCE_JUNCTION
    assert _ts_const(source, "SPLIT_COPY_JUNCTION") == SPLIT_COPY_JUNCTION
    assert stage["collector"] == COLLECTOR_BAY


def test_ts_modules_use_shared_kind_bay_constants() -> None:
    offenders = [
        path.name
        for path in sorted(APP_SRC.rglob("*.ts*"))
        if path.name not in BAY_LITERAL_ALLOWED
        and ".test." not in path.name
        and re.search(
            r'"track\.(bubbles_detect|bubbles_interpret|ocr|barcode)"',
            path.read_text("utf-8"),
        )
    ]
    assert offenders == []


def test_python_located_bays_are_plant_stations() -> None:
    literals = set()
    for path in (REPO / "src" / "core").rglob("*.py"):
        literals.update(
            re.findall(r'_emit_located\([^)]*bay="([^"]+)"', path.read_text("utf-8"))
        )
    assert literals
    assert literals <= STATIONS | {"pp"}


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name.split(".")[0])
def test_split_copies_merge_at_the_collector(path: Path) -> None:
    events = read_run_events(path)
    copies: dict[str, list[int]] = {}
    merges: dict[str, int] = {}
    for event in events:
        if event.get("kind") != "omr.file.process.located":
            continue
        attrs = event.get("attrs", {})
        sheet = event["sheet_id"]
        if attrs.get("junction") == SPLIT_COPY_JUNCTION:
            assert attrs["bay"] in KIND_TRACK_IDS
            copies.setdefault(sheet, []).append(event["seq"])
        elif attrs.get("junction") == "collector_assembled":
            merges[sheet] = event["seq"]
    for sheet, seqs in copies.items():
        assert merges.get(sheet, 0) > max(seqs), sheet


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name.split(".")[0])
def test_bubbles_copy_advances_from_detect_to_interpret(path: Path) -> None:
    events = read_run_events(path)
    detect: dict[str, int] = {}
    advance: dict[str, int] = {}
    merge: dict[str, int] = {}
    for event in events:
        if event.get("kind") != "omr.file.process.located":
            continue
        attrs = event.get("attrs", {})
        sheet = event["sheet_id"]
        if attrs.get("junction") == SPLIT_COPY_JUNCTION and attrs["bay"].endswith(
            "bubbles_detect"
        ):
            detect[sheet] = event["seq"]
        elif attrs.get("junction") == COPY_ADVANCE_JUNCTION:
            assert attrs["from_bay"] == "track.bubbles_detect"
            assert attrs["bay"] == "track.bubbles_interpret"
            advance[sheet] = event["seq"]
        elif attrs.get("junction") == "collector_assembled":
            merge[sheet] = event["seq"]
    assert set(advance) == set(detect)
    for sheet, seq in advance.items():
        assert detect[sheet] < seq < merge[sheet], sheet
