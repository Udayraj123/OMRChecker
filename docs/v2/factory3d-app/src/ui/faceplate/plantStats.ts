/** The four stat lines at the top of the faceplate. */
import { shortStationLabel } from "../../domain/plantBays.ts";
import { formatStepMs, formatWallClock } from "../eventLogModel.ts";
import type { ProjectedL0State } from "../../types/index.ts";

export interface StepDuration {
  ms: number;
  kind: string;
  fieldId?: string | null;
}

export interface PlantStatsModel {
  /** Text before each emphasised value of the first line. */
  dwell: string;
  wall: string;
  wallTitle: string;
  step: string;
  stepNote: string | null;
  workers: string;
  bayLoad: string;
  occupancy: string;
}

export function plantStatsModel({
  state,
  wallAtCursor,
  step,
  plantIncludesEvaluate,
  activeKindTracks,
  shortLabel = shortStationLabel,
}: {
  state: ProjectedL0State;
  wallAtCursor: string | null;
  step: StepDuration | null;
  plantIncludesEvaluate: boolean;
  activeKindTracks: readonly string[];
  shortLabel?: (id: string) => string;
}): PlantStatsModel {
  const { bayLoad } = state;
  const occupancy = Object.entries(state.occupancy || {})
    .filter(([, count]) => count > 0)
    .map(([id, count]) => `${shortLabel(id)}:${count}`)
    .join(" · ");
  const tracks = activeKindTracks.length
    ? ` · tracks ${activeKindTracks.map((id) => id.replace(/^track\./, "")).join("/")}`
    : "";
  return {
    dwell: `dwell ${state.dwellS.toFixed(2)}s · belt ×${state.beltScale.toFixed(2)} · wall `,
    wall: formatWallClock(wallAtCursor),
    wallTitle: wallAtCursor || "no event.ts",
    step: formatStepMs(step),
    stepNote: step ? `${step.kind}${step.fieldId ? `/${step.fieldId}` : ""}` : null,
    workers:
      `workers sheet ${state.sheetWorkers || 1}` +
      ` (config ${state.maxParallelWorkers || 1})` +
      ` · field ${state.maxParallelFields || 1}` +
      (state.rendezvousAtDetect ? " · detect rendezvous" : "") +
      ` · in flight ${state.inFlight}/${state.planned || "—"}`,
    bayLoad:
      `bay load detect ${bayLoad.detect} · collector ${bayLoad.collector ?? bayLoad.fields ?? bayLoad.interpret}` +
      (plantIncludesEvaluate ? ` · evaluate ${bayLoad.evaluate}` : "") +
      tracks,
    occupancy: `block occupancy ${occupancy || "—"}`,
  };
}
