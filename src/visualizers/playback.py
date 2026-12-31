# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""PlaybackSession host: start/stop/step/seek/speed over any VisualizerPlugin."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from src.visualizers.contract import PlaybackFrame, PluginConfig


class _CompiledScene(Protocol):
    @property
    def config(self) -> PluginConfig: ...


class _Plugin[Scene: _CompiledScene](Protocol):
    def build_scene(
        self,
        topology: dict[str, object],
        events: list[dict[str, object]],
        config: PluginConfig | None = None,
    ) -> Scene: ...

    def render_frame_at(self, compiled: Scene, play_t: float) -> PlaybackFrame: ...


@dataclass
class PlaybackSession[Scene: _CompiledScene]:
    plugin: _Plugin[Scene]
    compiled: Scene
    play_t: float = 0.0
    speed: float = 1.0
    playing: bool = False
    _history: list[PlaybackFrame] = field(default_factory=list)

    def start_playback(self) -> None:
        self.playing = True

    def stop_playback(self) -> None:
        self.playing = False

    def set_play_time(self, play_t: float) -> PlaybackFrame:
        self.play_t = max(play_t, 0.0)
        return self.get_frame()

    def move_play_steps(self, steps: int = 1) -> PlaybackFrame:
        delta = self.compiled.config.timing.step_duration_s * steps
        self.play_t = max(self.play_t + delta, 0.0)
        return self.get_frame()

    def set_speed(self, speed: float) -> None:
        self.speed = max(speed, 0.0)

    def update_play_clock(self, wall_dt_s: float) -> PlaybackFrame:
        if self.playing:
            self.play_t += wall_dt_s * self.speed
        return self.get_frame()

    def get_frame(self) -> PlaybackFrame:
        frame = self.plugin.render_frame_at(self.compiled, self.play_t)
        self._history.append(frame)
        return frame


def open_playback[Scene: _CompiledScene](
    plugin: _Plugin[Scene],
    topology: dict[str, object],
    events: list[dict[str, object]],
    config: PluginConfig | None = None,
) -> PlaybackSession[Scene]:
    compiled = plugin.build_scene(topology, events, config)
    return PlaybackSession(plugin, compiled)
