# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from src.visualizers.replay_html import write_replay_html

if TYPE_CHECKING:
    from pathlib import Path


def test_write_replay_html_embeds_events(tmp_path: Path) -> None:
    events = [
        {
            "seq": 1,
            "kind": "omr.directory.process",
            "status": "started",
            "sheets_planned": 1,
            "run_id": "r1",
            "span_id": "d",
            "attrs": {},
        }
    ]
    path = write_replay_html(tmp_path, events)
    html = path.read_text(encoding="utf-8")
    assert path.name == "replay.html"
    assert '"sheets_planned":1' in html
    assert "Hierarchical replay" in html
