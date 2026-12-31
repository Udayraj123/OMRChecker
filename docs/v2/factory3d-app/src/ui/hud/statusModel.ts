/** Text of the status strip and the low-confidence alarm. */
import type { ProjectedL0State } from "../../types/index.ts";

export interface PlantStatusModel {
  run: string;
  workers: string;
  clock: string;
  clockTitle: string | null;
  speed: string;
  state: string;
  cycle: string;
  latch: string;
  stepMs: string;
  stepTitle: string | null;
}

export function workersText(
  state: Pick<
    ProjectedL0State,
    "maxParallelWorkers" | "sheetWorkers" | "maxParallelFields" | "rendezvousAtDetect"
  >,
) {
  const configured = state.maxParallelWorkers || 1;
  const live = state.sheetWorkers || configured;
  const fields = state.maxParallelFields || 1;
  const rendezvous = state.rendezvousAtDetect ? " · rendezvous" : "";
  const sheets = live === configured ? `${live}` : `${live}/${configured}`;
  return `${sheets} sheet · ${fields} field${rendezvous}`;
}

export function playStateText({
  playing,
  cursor,
  maxSeq,
}: {
  playing: boolean;
  cursor: number;
  maxSeq: number;
}) {
  if (playing) return "running";
  return cursor >= maxSeq && maxSeq > 0 ? "complete" : "paused";
}

export function alarmText(lowSheets: readonly string[]) {
  return lowSheets.length ? `Low sheet confidence · ${lowSheets.join(", ")}` : "";
}
