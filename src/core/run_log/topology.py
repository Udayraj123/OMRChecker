# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Coarse L1 topology for sheet-level replay (source → bays → destination sinks).

Optional preprocessor junction nodes sit between ``ingress`` and ``detect`` when
the template declares preprocessors (decision 24 fine topology). Belt bays match
``TemplateFileRunner``: detect → kind tracks → collector → evaluate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.core.metrics.registry import DESTINATIONS
from src.core.run_log.kinds import KIND_FILE_LOCATED, preprocessor_kind
from src.core.run_log.plant_bays import (
    COLLECTOR_BAY,
    KIND_TRACK_IDS,
    NEXT_TRACK_AFTER,
    SPLIT_BAY,
    SPLIT_ENTRY_TRACK_IDS,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_SINK_NODES: Final[list[dict[str, str]]] = [
    {"id": destination, "role": "sink"} for destination in DESTINATIONS
]
_SINK_EDGES: Final[list[dict[str, str]]] = [
    {"from": "evaluate", "to": destination} for destination in DESTINATIONS
]

_TRACK_NODES: Final[list[dict[str, str]]] = [
    {"id": track_id, "role": "track"} for track_id in KIND_TRACK_IDS
]


def _belt_after_split() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split → each kind bay → collector → evaluate (+ sinks)."""
    nodes: list[dict[str, str]] = [
        {"id": SPLIT_BAY, "role": "split"},
        *_TRACK_NODES,
        {"id": COLLECTOR_BAY, "role": "bay", "label": "collector"},
        {"id": "evaluate", "role": "bay"},
        *_SINK_NODES,
    ]
    edges: list[dict[str, str]] = []
    edges.extend({"from": SPLIT_BAY, "to": id_} for id_ in SPLIT_ENTRY_TRACK_IDS)
    for track_id in KIND_TRACK_IDS:
        next_id = NEXT_TRACK_AFTER.get(track_id, COLLECTOR_BAY)
        edges.append({"from": track_id, "to": next_id})
    edges.append({"from": COLLECTOR_BAY, "to": "evaluate"})
    edges.extend(_SINK_EDGES)
    return nodes, edges


_BELT_NODES, _BELT_EDGES = _belt_after_split()

COARSE_SHEET_TOPOLOGY: Final[dict[str, object]] = {
    "version": 4,
    "nodes": [
        {"id": "ingress", "role": "source"},
        *_BELT_NODES,
    ],
    "edges": [
        {"from": "ingress", "to": SPLIT_BAY},
        *_BELT_EDGES,
    ],
}


def preprocessor_junction_id(preprocessor_name: str) -> str:
    """``CropOnMarkers`` → ``pp.crop_on_markers`` (topology node id)."""
    kind = preprocessor_kind(preprocessor_name)
    return f"pp.{kind.removeprefix('omr.file.preprocessor.')}"


def build_sheet_topology(
    *,
    preprocessor_names: Sequence[str] | None = None,
    junction_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Coarse plant; inserts preprocessor junctions when names or ids are provided."""
    ids = list(junction_ids or ())
    if not ids and preprocessor_names:
        ids = [preprocessor_junction_id(name) for name in preprocessor_names if name]
    if not ids:
        return {
            "version": COARSE_SHEET_TOPOLOGY["version"],
            "nodes": [dict(node) for node in COARSE_SHEET_TOPOLOGY["nodes"]],  # type: ignore[union-attr]
            "edges": [dict(edge) for edge in COARSE_SHEET_TOPOLOGY["edges"]],  # type: ignore[union-attr]
        }
    label_by_id = {
        preprocessor_junction_id(name): name
        for name in (preprocessor_names or ())
        if name
    }
    nodes: list[dict[str, str]] = [{"id": "ingress", "role": "source"}]
    edges: list[dict[str, str]] = []
    previous = "ingress"
    for node_id in ids:
        node: dict[str, str] = {"id": node_id, "role": "junction"}
        if node_id in label_by_id:
            node["label"] = label_by_id[node_id]
        nodes.append(node)
        edges.append({"from": previous, "to": node_id})
        previous = node_id
    belt_nodes, belt_edges = _belt_after_split()
    nodes.extend(belt_nodes)
    edges.append({"from": previous, "to": SPLIT_BAY})
    edges.extend(belt_edges)
    return {
        "version": COARSE_SHEET_TOPOLOGY["version"],
        "nodes": nodes,
        "edges": edges,
    }


def topology_from_events(
    events: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Rebuild topology including ``pp.*`` bays seen on ``located`` / preprocessor spans."""
    junction_ids: list[str] = []
    seen: set[str] = set()
    for event in events:
        bay = _located_or_preprocessor_junction(event)
        if bay is None or bay in seen:
            continue
        seen.add(bay)
        junction_ids.append(bay)
    return build_sheet_topology(junction_ids=junction_ids)


def _located_or_preprocessor_junction(
    event: Mapping[str, object],
) -> str | None:
    kind = str(event.get("kind") or "")
    if kind == KIND_FILE_LOCATED:
        attrs = event.get("attrs")
        if isinstance(attrs, dict):
            bay = attrs.get("bay")
            if isinstance(bay, str) and bay.startswith("pp."):
                return bay
        return None
    if kind.startswith("omr.file.preprocessor."):
        suffix = kind.removeprefix("omr.file.preprocessor.").split(".", 1)[0]
        return f"pp.{suffix}"
    return None
