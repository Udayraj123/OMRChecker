# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.core.run_log.plant_bays import ANSWERS_BAY, KIND_TRACK_IDS
from src.core.run_log.topology import (
    COARSE_SHEET_TOPOLOGY,
    build_sheet_topology,
    preprocessor_junction_id,
    topology_from_events,
)


def test_preprocessor_junction_id_snakes_pascal_name() -> None:
    assert preprocessor_junction_id("CropOnMarkers") == "pp.crop_on_markers"
    assert preprocessor_junction_id("CropPage") == "pp.crop_page"


def test_build_sheet_topology_inserts_junctions_between_ingress_and_detect() -> None:
    topo = build_sheet_topology(
        preprocessor_names=["CropPage", "CropOnMarkers"],
    )
    nodes = [node["id"] for node in topo["nodes"]]  # type: ignore[index]
    assert nodes[:4] == [
        "ingress",
        "pp.crop_page",
        "pp.crop_on_markers",
        "detect",
    ]
    assert ANSWERS_BAY in nodes
    for track_id in KIND_TRACK_IDS:
        assert track_id in nodes
    edges = {(edge["from"], edge["to"]) for edge in topo["edges"]}  # type: ignore[index]
    assert ("ingress", "pp.crop_page") in edges
    assert ("pp.crop_on_markers", "detect") in edges
    assert ("detect", "track.bubbles") in edges
    assert ("track.bubbles", ANSWERS_BAY) in edges
    assert (ANSWERS_BAY, "evaluate") in edges
    assert ("ingress", "detect") not in edges
    assert ("detect", "evaluate") not in edges
    # Junctions must not downgrade the coarse schema version.
    assert topo["version"] == COARSE_SHEET_TOPOLOGY["version"]


def test_build_sheet_topology_without_names_matches_coarse() -> None:
    topo = build_sheet_topology()
    assert topo["nodes"] == COARSE_SHEET_TOPOLOGY["nodes"]
    assert topo["edges"] == COARSE_SHEET_TOPOLOGY["edges"]
    assert topo["version"] == COARSE_SHEET_TOPOLOGY["version"]


def test_topology_from_events_reads_located_pp_bays() -> None:
    events = [
        {
            "kind": "omr.file.process.located",
            "attrs": {"bay": "pp.crop_page", "preprocessor": "CropPage"},
            "seq": 1,
        },
        {
            "kind": "omr.file.process.located",
            "attrs": {"bay": "pp.crop_on_markers", "preprocessor": "CropOnMarkers"},
            "seq": 2,
        },
        {
            "kind": "omr.file.process.located",
            "attrs": {"bay": "detect"},
            "seq": 3,
        },
    ]
    topo = topology_from_events(events)
    nodes = [node["id"] for node in topo["nodes"]]  # type: ignore[index]
    assert "pp.crop_page" in nodes
    assert "pp.crop_on_markers" in nodes
