/**
 * PassWave Gantt — derive bars from finished field/reduce leaves.
 * Mirrors Python `_phase_for_event` / PassPlan phases (detect→reduce→interpret|produce).
 */

import type { FactoryEvent } from "../types/index.ts";

export type PassPhase = "detect" | "reduce" | "interpret" | "produce" | "analytics";

interface PassWaveBar {
  fieldId: string;
  phase: PassPhase;
  barrier: boolean;
  durationS: number;
  seq: number;
  kind: string;
  color: string;
}

export interface PassWaveBoard {
  bars: PassWaveBar[];
  maxDuration: number;
  reduceFinished: boolean;
  phaseOrder: readonly PassPhase[];
}

export const PHASE_ORDER: readonly PassPhase[] = [
  "detect",
  "produce",
  "reduce",
  "interpret",
  "analytics",
] as const;

const PHASE_COLORS: Readonly<Record<PassPhase, string>> = {
  detect: "#1d4e89",
  reduce: "#0f766e",
  interpret: "#166534",
  produce: "#854d0e",
  analytics: "#6b21a8",
};

function fieldIdOf(event: FactoryEvent): string {
  const attrs = event.attrs;
  const fromAttrs = attrs?.field_id;
  if (typeof fromAttrs === "string" || typeof fromAttrs === "number") {
    return String(fromAttrs);
  }
  if (typeof event.field_id === "string" || typeof event.field_id === "number") {
    return String(event.field_id);
  }
  return "";
}

export function phaseForEvent(
  event: FactoryEvent | null | undefined,
): PassPhase | null {
  if (!event || event.status === "started") return null;
  const kind = event.kind || "";
  const fieldId = fieldIdOf(event);
  if (kind.startsWith("omr.file.detection.") && fieldId) return "detect";
  if (kind === "omr.file.interpretation.bubbles_threshold.threshold_calculation") {
    return "reduce";
  }
  if (
    kind.startsWith("omr.file.interpretation.") &&
    kind !== "omr.file.interpretation.bubbles_threshold.threshold_calculation" &&
    fieldId
  ) {
    if (event.attrs?.phase === "produce") return "produce";
    return "interpret";
  }
  return null;
}

export function collectPassWaveBars(
  eventsUpTo: FactoryEvent[] | null | undefined,
  options: { sheetId?: string | null; maxBars?: number } = {},
): PassWaveBoard {
  const sheetId = options.sheetId ?? null;
  const maxBars = options.maxBars ?? 48;
  const bars: PassWaveBar[] = [];
  let reduceFinished = false;
  for (const event of eventsUpTo || []) {
    if (sheetId && event.sheet_id && event.sheet_id !== sheetId) continue;
    const phase = phaseForEvent(event);
    if (!phase) continue;
    if (phase === "reduce") reduceFinished = true;
    const durationS = Number(event.duration_s) || 0;
    bars.push({
      fieldId: fieldIdOf(event) || "(file)",
      phase,
      barrier: phase === "reduce",
      durationS,
      seq: event.seq || 0,
      kind: event.kind || "",
      color: PHASE_COLORS[phase],
    });
  }
  bars.sort((a, b) => a.seq - b.seq);
  const capped = bars.length > maxBars ? bars.slice(-maxBars) : bars;
  let maxDuration = 0;
  for (const bar of capped) {
    if (bar.durationS > maxDuration) maxDuration = bar.durationS;
  }
  return {
    bars: capped,
    maxDuration: maxDuration || 0.001,
    reduceFinished,
    phaseOrder: PHASE_ORDER,
  };
}

export interface PassWaveRow {
  key: string;
  label: string;
  title: string;
  widthPct: number;
  color: string;
  durationText: string;
}

/** The rows of the interpret / detect faceplate strip. */
export function passWaveRows(board: PassWaveBoard): PassWaveRow[] {
  return board.bars.map((bar, index) => {
    const label = `${bar.fieldId} · ${bar.phase}${bar.barrier ? " ⟂" : ""}`;
    return {
      key: `${bar.seq}:${index}`,
      label,
      title: `${label} · ${bar.durationS.toFixed(3)}s`,
      widthPct: Math.max(4, Math.round((bar.durationS / board.maxDuration) * 100)),
      color: bar.color,
      durationText: `${bar.durationS.toFixed(2)}s`,
    };
  });
}
