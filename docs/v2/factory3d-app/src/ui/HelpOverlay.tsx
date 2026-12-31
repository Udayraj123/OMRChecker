import { usePlantState } from "../store/plantStore.ts";
import { usePlantActions } from "./actionsContext.ts";

export function HelpOverlay() {
  const open = usePlantState((state) => state.helpOpen);
  const actions = usePlantActions();
  return (
    <div
      id="help-overlay"
      className={open ? "open" : undefined}
      role="dialog"
      aria-modal="true"
      aria-labelledby="help-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) actions?.closeHelp();
      }}
    >
      <div id="help-card">
        <h2 id="help-title">Controls</h2>
        <p>Glowing stations, wall panels, and sheet packets are double-clickable.</p>
        <HelpKeys />
        <ThingsToTry />
        <button
          type="button"
          className="help-close"
          id="help-close"
          onClick={() => actions?.closeHelp()}
        >
          Close
        </button>
      </div>
    </div>
  );
}

function HelpKeys() {
  return (
    <dl>
      <dt>Mouse</dt>
      <dd>
        Drag to orbit, wheel to zoom. Right-drag or Shift-drag to pan, including up and
        down
      </dd>
      <dt>Space</dt>
      <dd>Play / pause</dd>
      <dt>→ / L / .</dt>
      <dd>Step forward</dd>
      <dt>← / ,</dt>
      <dd>Step back</dd>
      <dt>↑ / Backspace</dt>
      <dd>
        Up one level / leave bay room (in evaluate: ↑↓ scroll the sheet table; Backspace
        leaves)
      </dd>
      <dt>[ / ]</dt>
      <dd>In evaluate bay: cycle focused eval sheet tabs</dd>
      <dt>F</dt>
      <dd>
        Free camera: click the view, then mouse looks; W/A/S/D move, Space/E up, C/Q
        down, Shift sprints (3×), wheel changes speed; F or Esc returns to orbit
      </dd>
      <dt>? / F1</dt>
      <dd>Toggle this help</dd>
      <dt>Esc</dt>
      <dd>Close help, or leave room / go up</dd>
      <dt>Latch on</dt>
      <dd>
        Default. Rendezvous + reduce holds; sheet copies fan onto parallel bubbles/OCR
        tracks, one packet continues after fields merge.
      </dd>
      <dt>Latch off</dt>
      <dd>Raw scrub — packets follow located seq with no presentation holds.</dd>
      <dt>Latch rendezvous</dt>
      <dd>Only hold sheets at detect until peer sheets enter detect.</dd>
      <dt>Latch reduce</dt>
      <dd>Only hold track→fields until threshold_calculation finishes.</dd>
    </dl>
  );
}

function ThingsToTry() {
  return (
    <>
      <h3>Things to try</h3>
      <p>Pick UPSC-mock in the sample list: it has an evaluate bay.</p>
      <ol>
        <li>Press Space to play or pause; + and - change the speed.</li>
        <li>Double-click the bubbles interpret bay to open the field towers.</li>
        <li>Use → ← End and Home to move through its field pages.</li>
        <li>Press Backspace to leave; entering again follows the playback position.</li>
        <li>In the evaluate bay, [ ] pick a sheet and ↓ ↑ scroll its table.</li>
        <li>Click an event log row to jump the whole view to that moment.</li>
        <li>Switch samples inside a room to return to the plant overview.</li>
      </ol>
    </>
  );
}
