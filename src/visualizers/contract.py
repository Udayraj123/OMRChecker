# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""L3 visualizer plugin contract (Phase 6).

Plugins take ``(topology, events, plugin_config)``. Timing is plugin-owned
(``play_t`` may diverge from wall). Prometheus remains a sink, not a plugin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class TimingPolicy:
    """How the plugin maps event ``seq`` / optional wall times into ``play_t``."""

    mode: str = "aesthetic"  # aesthetic | hybrid | wall
    step_duration_s: float = 0.25


@dataclass(frozen=True)
class PluginConfig:
    timing: TimingPolicy = field(default_factory=TimingPolicy)
    params: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PlaybackFrame:
    play_t: float
    cursor_seq: int
    aggregates: dict[str, object]
    entity_locations: dict[str, str]


class VisualizerPlugin(Protocol):
    """Replayable scene over L0 events + L1 topology."""

    plugin_id: str
    config_schema: dict[str, object]
    defaults: PluginConfig

    def build_scene(
        self,
        topology: dict[str, object],
        events: list[dict[str, object]],
        config: PluginConfig,
    ) -> object:
        """Build an immutable compiled scene for attach_host / playback."""
        ...

    def render_frame_at(self, compiled: object, play_t: float) -> PlaybackFrame:
        """Project the scene at plugin time ``play_t``."""
        ...

    def attach_host(self, compiled: object) -> None:
        """Optional host hook when the scene is attached (no-op in pure plugins)."""
        ...


PIPELINE_V1_DEFAULTS = PluginConfig(
    TimingPolicy("aesthetic", 0.2),
    {"show_labels": True, "packet_style": "sheet"},
)

PIPELINE_V1_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "timing": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["aesthetic", "hybrid", "wall"]},
                "step_duration_s": {"type": "number", "minimum": 0.01},
            },
        },
        "params": {
            "type": "object",
            "properties": {
                "show_labels": {"type": "boolean"},
                "packet_style": {"type": "string"},
            },
        },
    },
}
