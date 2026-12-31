import { animIdleTitle } from "../../domain/playbackSeek.ts";
import { usePlantState } from "../../store/plantStore.ts";
import type { PlantStatusModel } from "./statusModel.ts";

const CELLS: readonly {
  tag: string;
  key: Exclude<keyof PlantStatusModel, "clockTitle" | "stepTitle">;
  id: string;
  titleKey?: "clockTitle" | "stepTitle";
}[] = [
  { tag: "run", key: "run", id: "ps-run" },
  { tag: "workers", key: "workers", id: "ps-workers" },
  { tag: "clock", key: "clock", id: "ps-clock", titleKey: "clockTitle" },
  { tag: "speed", key: "speed", id: "ps-speed" },
  { tag: "state", key: "state", id: "ps-state" },
  { tag: "cycle", key: "cycle", id: "ps-cycle" },
  { tag: "latch", key: "latch", id: "ps-latch" },
  { tag: "step", key: "stepMs", id: "ps-step-ms", titleKey: "stepTitle" },
];

/** The anim chip sits between the state and cycle cells. */
const ANIM_POSITION = 5;

function AnimChip() {
  const label = usePlantState((state) => state.animLabel);
  return (
    <span title="Plant motion settled for the current scrub cursor">
      <span className="tag">anim</span>{" "}
      <span
        id="ps-anim"
        className={label ? (label === "idle" ? "idle" : "busy") : undefined}
        title={label ? animIdleTitle(label) : undefined}
      >
        {label ?? "idle"}
      </span>
    </span>
  );
}

function StatusStrip({ status }: { status: PlantStatusModel }) {
  const cells = CELLS.map(({ tag, key, id, titleKey }) => (
    <span key={id}>
      <span className="tag">{tag}</span>{" "}
      <span id={id} title={(titleKey && status[titleKey]) ?? undefined}>
        {status[key]}
      </span>
    </span>
  ));
  return (
    <div id="plant-status">
      {cells.slice(0, ANIM_POSITION)}
      <AnimChip />
      {cells.slice(ANIM_POSITION)}
    </div>
  );
}

export function PlantStatus() {
  return <StatusStrip status={usePlantState((state) => state.status)} />;
}
