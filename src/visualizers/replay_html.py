# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Write a self-contained HTML playground that replays saved run events."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.core.run_log.topology import COARSE_SHEET_TOPOLOGY

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def write_replay_html(
    output_dir: Path,
    events: Sequence[dict[str, object]],
    topology: dict[str, object] | None = None,
) -> Path:
    """Emit ``replay.html`` next to ``run_events.ndjson`` for hierarchical scrubbing."""
    path = output_dir / "replay.html"
    replay_data = {
        "topology": topology if topology is not None else COARSE_SHEET_TOPOLOGY,
        "events": list(events),
    }
    path.write_text(_html_document(replay_data), encoding="utf-8")
    return path


def _html_document(replay_data: dict[str, object]) -> str:
    replay_json = json.dumps(replay_data, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>OMRChecker hierarchical run replay</title>
  <style>
    :root {{ color-scheme: light; }}
    body {{ font-family: ui-sans-serif, system-ui, sans-serif; margin: 1.25rem; }}
    h1 {{ font-size: 1.25rem; margin: 0 0 0.35rem; }}
    .lead {{ color: #555; margin: 0 0 1rem; }}
    #controls {{ margin: 0.75rem 0; }}
    button, input[type=range] {{ margin-right: 0.45rem; }}
    #hud {{ font-variant-numeric: tabular-nums; margin-left: 0.5rem; }}
    #crumbs {{ margin: 0.5rem 0 0.75rem; font-size: 0.92rem; }}
    #crumbs button {{ background: none; border: none; color: #0b5fff; cursor: pointer;
                     padding: 0; margin-right: 0.15rem; }}
    #stage {{ border: 1px solid #ccc; min-height: 240px; padding: 0.75rem; }}
    .node {{ display: block; width: 100%; text-align: left; margin: 0.35rem 0;
             padding: 0.55rem 0.7rem; border-radius: 6px; border: 1px solid #dbe1f1;
             background: #eef2ff; cursor: default; }}
    .node.has-children {{ cursor: pointer; background: #e0e7ff; }}
    .node .kind {{ font-family: ui-monospace, monospace; font-size: 0.86rem; }}
    .node .meta {{ color: #555; font-size: 0.8rem; margin-top: 0.2rem; }}
    .sink {{ background: #ecfdf5; border-color: #a7f3d0; }}
    #empty {{ color: #777; padding: 0.75rem; }}
  </style>
</head>
<body>
  <h1>Hierarchical replay</h1>
  <p class="lead">Top level shows coarse spans. Click a row with children to drill in;
     scrubber steps only the visible level.</p>
  <div id="controls">
    <button id="play" type="button">Play</button>
    <button id="pause" type="button">Pause</button>
    <button id="step" type="button">Step</button>
    <button id="up" type="button">Up</button>
    <label>Seek <input id="seek" type="range" min="0" max="0" value="0"/></label>
    <span id="hud"></span>
  </div>
  <div id="crumbs"></div>
  <div id="stage"></div>
  <script type="application/json" id="run-data">{replay_json}</script>
  <script>
    const payload = JSON.parse(document.getElementById("run-data").textContent);
    const events = payload.events;
    const stage = document.getElementById("stage");
    const hud = document.getElementById("hud");
    const crumbsEl = document.getElementById("crumbs");
    const seek = document.getElementById("seek");
    const maxSeq = events.reduce((m, e) => Math.max(m, e.seq || 0), 0);

    let cursor = 0;
    let playing = false;
    let timer = null;
    let focusParent = null; // null = top-level
    const crumbStack = [{{ id: null, label: "run" }}];

    function shortKind(kind) {{
      return String(kind || "").replace(/^omr\\.(directory|file)\\./, "");
    }}

    function stopPlay() {{
      playing = false;
      if (timer) {{
        clearInterval(timer);
        timer = null;
      }}
    }}

    function buildIndex(cursorSeq) {{
      const bySpan = new Map();
      const children = new Map();
      for (const event of events) {{
        if ((event.seq || 0) > cursorSeq) break;
        const spanId = event.span_id;
        if (!spanId) continue;
        const parent = event.parent_id == null ? null : String(event.parent_id);
        const node = bySpan.get(spanId) || {{
          span_id: spanId,
          kind: event.kind,
          parent_id: parent,
          status: event.status || "",
          duration_s: null,
          sheet_id: event.sheet_id || null,
          field_id: event.field_id || (event.attrs && event.attrs.field_id) || null,
          destination: event.destination || (event.attrs && event.attrs.destination) || null,
          child_ids: [],
        }};
        node.kind = event.kind;
        node.status = event.status || node.status;
        if (event.duration_s != null) node.duration_s = event.duration_s;
        if (event.sheet_id) node.sheet_id = event.sheet_id;
        if (event.destination || (event.attrs && event.attrs.destination)) {{
          node.destination = event.destination || event.attrs.destination;
        }}
        bySpan.set(spanId, node);
        if (!children.has(parent)) children.set(parent, []);
        const list = children.get(parent);
        if (!list.includes(spanId)) list.push(spanId);
      }}
      for (const [parent, ids] of children.entries()) {{
        if (parent != null && bySpan.has(parent)) {{
          bySpan.get(parent).child_ids = ids;
        }}
      }}
      return {{ bySpan, children }};
    }}

    function visibleSteps(cursorSeq) {{
      const {{ bySpan, children }} = buildIndex(cursorSeq);
      const ids = children.get(focusParent) || [];
      return ids.map((id) => bySpan.get(id)).filter(Boolean);
    }}

    function renderCrumbs() {{
      crumbsEl.innerHTML = crumbStack.map((crumb, index) => {{
        const label = crumb.label;
        if (index === crumbStack.length - 1) return `<span>${{label}}</span>`;
        return `<button type="button" data-depth="${{index}}">${{label}}</button><span> / </span>`;
      }}).join("");
      crumbsEl.querySelectorAll("button[data-depth]").forEach((button) => {{
        button.onclick = () => {{
          const depth = Number(button.dataset.depth);
          while (crumbStack.length > depth + 1) crumbStack.pop();
          focusParent = crumbStack[crumbStack.length - 1].id;
          stopPlay();
          render();
        }};
      }});
    }}

    function render() {{
      const nodes = visibleSteps(cursor);
      if (nodes.length === 0) {{
        stage.innerHTML = `<div id="empty">No spans at this level up to seq ${{cursor}}.</div>`;
      }} else {{
        stage.innerHTML = nodes.map((node) => {{
          const hasChildren = (node.child_ids || []).length > 0;
          const sink = node.kind === "omr.file.process.routed" || (node.destination != null);
          const cls = ["node", hasChildren ? "has-children" : "", sink ? "sink" : ""]
            .filter(Boolean).join(" ");
          const dur = node.duration_s == null ? "" : ` · ${{Number(node.duration_s).toFixed(4)}}s`;
          const field = node.field_id ? ` · field ${{node.field_id}}` : "";
          const sheet = node.sheet_id ? ` · ${{node.sheet_id}}` : "";
          const dest = node.destination ? ` · → ${{node.destination}}` : "";
          return `<button type="button" class="${{cls}}" data-span="${{node.span_id}}"
                    data-drill="${{hasChildren ? "1" : "0"}}">
                    <div class="kind">${{shortKind(node.kind)}}</div>
                    <div class="meta">${{node.status}}${{dur}}${{sheet}}${{field}}${{dest}}</div>
                  </button>`;
        }}).join("");
        stage.querySelectorAll("button[data-drill='1']").forEach((button) => {{
          button.onclick = () => {{
            const spanId = button.dataset.span;
            const label = button.querySelector(".kind").textContent;
            focusParent = spanId;
            crumbStack.push({{ id: spanId, label }});
            stopPlay();
            render();
          }};
        }});
      }}
      hud.textContent = `seq ${{cursor}} / ${{maxSeq}} · level nodes ${{nodes.length}}`;
      seek.max = String(maxSeq);
      seek.value = String(cursor);
      renderCrumbs();
    }}

    document.getElementById("play").onclick = () => {{
      if (cursor >= maxSeq) cursor = 0;
      playing = true;
      if (timer) return;
      timer = setInterval(() => {{
        if (!playing) return;
        if (cursor >= maxSeq) {{ stopPlay(); return; }}
        cursor += 1;
        render();
      }}, 120);
      render();
    }};
    document.getElementById("pause").onclick = () => {{ stopPlay(); }};
    document.getElementById("step").onclick = () => {{
      stopPlay();
      cursor = Math.min(cursor + 1, maxSeq);
      render();
    }};
    document.getElementById("up").onclick = () => {{
      if (crumbStack.length <= 1) return;
      crumbStack.pop();
      focusParent = crumbStack[crumbStack.length - 1].id;
      stopPlay();
      render();
    }};
    seek.oninput = () => {{
      stopPlay();
      cursor = Number(seek.value);
      render();
    }};
    render();
  </script>
</body>
</html>
"""
