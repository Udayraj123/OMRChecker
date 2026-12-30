import { usePlantState } from "../store/plantStore.ts";
import { usePlantActions } from "./actionsContext.ts";

function SamplePicker() {
  const samples = usePlantState((state) => state.samples);
  const sampleId = usePlantState((state) => state.sampleId);
  const actions = usePlantActions();
  return (
    <label>
      Sample
      <select
        id="sample"
        value={sampleId}
        onChange={(event) => actions?.pickSample(event.currentTarget.value)}
      >
        {samples.map((sample) => (
          <option key={sample.id} value={sample.id}>
            {sample.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Header() {
  const sourceText = usePlantState((state) => state.sourceText);
  const actions = usePlantActions();
  return (
    <header>
      <h1>factory3d.v1</h1>
      <p className="lead">
        Hierarchical plant: L0 sheet packets on the belt; click a sheet or bay to zoom
        into L1 child spans. Packets tint by <code>route_reason</code> at the chutes.
      </p>
      <SamplePicker />
      <span id="source">{sourceText}</span>
      <button
        id="help-btn"
        type="button"
        title="Keyboard shortcuts (?)"
        onClick={() => actions?.toggleHelp()}
      >
        Help
      </button>
    </header>
  );
}
