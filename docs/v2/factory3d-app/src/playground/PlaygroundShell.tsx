import { useEffect } from "react";
import { mountFactoryPlayground } from "@factory3d/playground_boot.js";
import type { FactoryDemoApi } from "../types";

/**
 * Hosts the factory3d DOM contract expected by playground_boot.js
 * (ids: viewport, sample, seek, faceplate, …), then mounts the Three runtime.
 */
export function PlaygroundShell() {
  useEffect(() => {
    let api: FactoryDemoApi | null = null;
    try {
      api = mountFactoryPlayground();
    } catch (err) {
      console.error(err);
    }
    if (api) {
      void api.loadCatalog().catch((err: unknown) => {
        console.error(err);
      });
    }
    return () => {
      api?.dispose();
    };
  }, []);

  return (
    <div className="playground-root">
      <header>
        <h1>factory3d.v1</h1>
        <p className="lead">
          Hierarchical plant: L0 sheet packets on the belt; click a sheet or bay to zoom
          into L1 child spans. Packets tint by <code>route_reason</code> at the chutes.
        </p>
        <label>
          Sample
          <select id="sample" />
        </label>
        <span id="source">Loading catalog…</span>
        <button id="help-btn" type="button" title="Keyboard shortcuts (?)">
          Help
        </button>
      </header>

      <div
        id="help-overlay"
        role="dialog"
        aria-modal="true"
        aria-labelledby="help-title"
      >
        <div id="help-card">
          <h2 id="help-title">Controls</h2>
          <p>Glowing stations, wall panels, and sheet packets are double-clickable.</p>
          <dl>
            <dt>Space</dt>
            <dd>Play / pause</dd>
            <dt>→ / L / .</dt>
            <dd>Step forward</dd>
            <dt>← / ,</dt>
            <dd>Step back</dd>
            <dt>↑ / Backspace</dt>
            <dd>
              Up one level / leave bay room (in evaluate: ↑↓ scroll the sheet table;
              Backspace leaves)
            </dd>
            <dt>[ / ]</dt>
            <dd>In evaluate bay: cycle focused eval sheet tabs</dd>
            <dt>? / F1</dt>
            <dd>Toggle this help</dd>
            <dt>Esc</dt>
            <dd>Close help, or leave room / go up</dd>
            <dt>Latch on</dt>
            <dd>
              Default. Rendezvous + reduce holds; sheet copies fan onto parallel
              bubbles/OCR tracks, one packet continues after fields merge.
            </dd>
            <dt>Latch off</dt>
            <dd>Raw scrub — packets follow located seq with no presentation holds.</dd>
            <dt>Latch rendezvous</dt>
            <dd>Only hold sheets at detect until peer sheets enter detect.</dd>
            <dt>Latch reduce</dt>
            <dd>Only hold track→fields until threshold_calculation finishes.</dd>
          </dl>
          <button type="button" className="help-close" id="help-close">
            Close
          </button>
        </div>
      </div>

      <div id="viewport">
        <div id="hud-metrics">
          <div className="panel" id="hud-sheet-hist">
            <div className="hist-title">
              sheet duration · omr_sheet_duration_seconds
            </div>
            <div className="spark" id="hud-sheet-spark" />
            <div className="spark-labels" id="hud-sheet-labels" />
          </div>
        </div>
        <div id="crumbs">run</div>
        <div id="alarm-banner" role="status" />
        <div id="plant-status">
          <span>
            <span className="tag">run</span> <span id="ps-run">—</span>
          </span>
          <span>
            <span className="tag">workers</span> <span id="ps-workers">—</span>
          </span>
          <span>
            <span className="tag">clock</span> <span id="ps-clock">—</span>
          </span>
          <span>
            <span className="tag">speed</span> <span id="ps-speed">1×</span>
          </span>
          <span>
            <span className="tag">state</span> <span id="ps-state">idle</span>
          </span>
          <span title="Plant motion settled for the current scrub cursor">
            <span className="tag">anim</span> <span id="ps-anim">idle</span>
          </span>
          <span>
            <span className="tag">cycle</span> <span id="ps-cycle">—</span>
          </span>
          <span>
            <span className="tag">latch</span> <span id="ps-latch">off</span>
          </span>
          <span>
            <span className="tag">step</span> <span id="ps-step-ms">—</span>
          </span>
        </div>
        <aside id="faceplate">
          <div
            id="faceplate-resize"
            className="resize-handle resize-handle-x"
            title="Drag to resize faceplate width"
            role="separator"
            aria-orientation="vertical"
          />
          <h2 id="face-title">Level</h2>
          <p className="hint" id="face-hint">
            Double-click a sheet packet to open it. Chute packets show{" "}
            <code>route_reason</code> / diagnosis on the faceplate.
          </p>
          <div id="children" />
          <div id="event-log-panel">
            <div className="event-log-head">
              <span className="hist-title">event log</span>
              <label className="follow-latest">
                <input id="follow-latest" type="checkbox" defaultChecked />
                follow
              </label>
            </div>
            <div id="event-log-meta" className="meta" />
            <div
              id="event-log-resize"
              className="resize-handle resize-handle-y"
              title="Drag to resize event log height"
              role="separator"
              aria-orientation="horizontal"
            />
            <div id="event-log" />
          </div>
        </aside>
      </div>

      <footer>
        <input id="file" type="file" accept=".ndjson,.jsonl,.json,text/plain" />
        <button id="play" type="button" disabled>
          Play
        </button>
        <button id="pause" type="button" disabled>
          Pause
        </button>
        <button id="step" type="button" disabled>
          Step
        </button>
        <button id="up" type="button" disabled>
          Up
        </button>
        <label className="seek-label" title="Scrub run_events by seq">
          Seek{" "}
          <input id="seek" type="range" min={0} max={0} defaultValue={0} disabled />
        </label>
        <label>
          Speed
          <input
            id="speed"
            type="range"
            min={0.25}
            max={4}
            step={0.25}
            defaultValue={1}
          />
          <span id="speed-label">1×</span>
        </label>
        <label>
          Latch
          <select
            id="fe-latch"
            defaultValue="on"
            title="Default on: rendezvous + reduce holds; parallel track copies. Off = raw scrub. Does not rewrite seq."
          >
            <option value="on">on (default)</option>
            <option value="off">off — raw scrub</option>
            <option value="rendezvous">rendezvous only</option>
            <option value="reduce">reduce only</option>
          </select>
        </label>
        <span id="clock">seq 0 / 0</span>
      </footer>
    </div>
  );
}
