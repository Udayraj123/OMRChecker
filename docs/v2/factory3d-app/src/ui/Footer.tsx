import { canGoUp } from "../domain/location.ts";
import { LATCH_OPTION_HELP, type LatchMode } from "../domain/feLatch.ts";
import { usePlantState } from "../store/plantStore.ts";
import { usePlantActions } from "./actionsContext.ts";
import { WallTimeline } from "./WallTimeline.tsx";

const isLatchMode = (value: string): value is LatchMode => value in LATCH_OPTION_HELP;

function FilePicker() {
  const actions = usePlantActions();
  return (
    <input
      id="file"
      type="file"
      accept=".ndjson,.jsonl,.json,.gz,text/plain"
      onChange={(event) => {
        const file = event.currentTarget.files?.[0];
        if (file) actions?.loadFile(file);
      }}
    />
  );
}

function TransportButtons() {
  const enabled = usePlantState((state) => state.controlsEnabled);
  const upEnabled = usePlantState((state) => canGoUp(state.location));
  const actions = usePlantActions();
  return (
    <>
      <button
        id="play"
        type="button"
        disabled={!enabled}
        onClick={() => actions?.play()}
      >
        Play
      </button>
      <button
        id="pause"
        type="button"
        disabled={!enabled}
        onClick={() => actions?.pause()}
      >
        Pause
      </button>
      <button
        id="step"
        type="button"
        disabled={!enabled}
        onClick={() => actions?.step()}
      >
        Step
      </button>
      <button id="up" type="button" disabled={!upEnabled} onClick={() => actions?.up()}>
        Up
      </button>
    </>
  );
}

function SeekSlider() {
  const enabled = usePlantState((state) => state.controlsEnabled);
  const cursor = usePlantState((state) => state.cursor);
  const maxSeq = usePlantState((state) => state.maxSeq);
  const actions = usePlantActions();
  return (
    <label className="seek-label" title="Scrub run_events by seq">
      Seek{" "}
      <input
        id="seek"
        type="range"
        min={0}
        max={maxSeq}
        value={cursor}
        disabled={!enabled}
        onChange={(event) => actions?.seek(Number(event.currentTarget.value))}
      />
    </label>
  );
}

function SpeedSlider() {
  const speed = usePlantState((state) => state.speed);
  const actions = usePlantActions();
  return (
    <label>
      Speed
      <input
        id="speed"
        type="range"
        min={0.25}
        max={4}
        step={0.25}
        value={speed}
        onChange={(event) => actions?.setSpeed(Number(event.currentTarget.value))}
      />
      <span id="speed-label">{`${speed}×`}</span>
    </label>
  );
}

function LatchPicker() {
  const mode = usePlantState((state) => state.latchMode);
  const actions = usePlantActions();
  return (
    <label>
      Latch
      <select
        id="fe-latch"
        value={mode}
        title={LATCH_OPTION_HELP[mode]}
        onChange={(event) => {
          const { value } = event.currentTarget;
          if (isLatchMode(value)) actions?.setLatch(value);
        }}
      >
        <option value="on">on (default)</option>
        <option value="off">off — raw scrub</option>
        <option value="rendezvous">rendezvous only</option>
      </select>
    </label>
  );
}

function FlyButton() {
  const active = usePlantState((state) => state.freeFly);
  const actions = usePlantActions();
  return (
    <button
      id="fly-btn"
      type="button"
      className={active ? "active" : undefined}
      title="Free camera: click the view to look, WASD move, Space/E up, C/Q down, Shift sprint (F)"
      onClick={(event) => {
        actions?.toggleFly();
        // Keep Space from re-activating the focused button while flying.
        event.currentTarget.blur();
      }}
    >
      Fly
    </button>
  );
}

function SeqClock() {
  return <span id="clock">{usePlantState((state) => state.clockText)}</span>;
}

export function Footer() {
  return (
    <footer>
      <WallTimeline />
      <FilePicker />
      <TransportButtons />
      <SeekSlider />
      <SpeedSlider />
      <LatchPicker />
      <FlyButton />
      <SeqClock />
    </footer>
  );
}
