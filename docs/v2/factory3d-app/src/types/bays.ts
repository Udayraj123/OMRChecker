/**
 * Coarse plant bay ids — mirrors `docs/v2/factory3d/plant_bays.js`
 * and Python `src.core.run_log.plant_bays`.
 */

export const STAGE_BAYS = {
  ingress: "ingress",
  detect: "detect",
  collector: "collector",
  /** @deprecated legacy merge id — normalize to collector */
  fields: "fields",
  /** @deprecated legacy merge id — normalize to collector */
  interpret: "interpret",
  evaluate: "evaluate",
} as const;

export type StageBayId = (typeof STAGE_BAYS)[keyof typeof STAGE_BAYS];

export const COLLECTOR_ALIASES = [
  "collector",
  "fields",
  "answers",
  "interpret",
] as const;

export const SINK_STATION_IDS = ["Results", "MultiMarked", "Errors"] as const;

export type SinkStationId = (typeof SINK_STATION_IDS)[number];

/** Preprocessor junction on the belt, e.g. `pp.CropPage`. */
export type PreprocessorBayId = `pp.${string}`;

export type BayId = StageBayId | SinkStationId | PreprocessorBayId | string;

export function isSinkStationId(id: string): id is SinkStationId {
  return (SINK_STATION_IDS as readonly string[]).includes(id);
}

export function isPreprocessorBayId(id: string): id is PreprocessorBayId {
  return id.startsWith("pp.");
}

export function isCollectorBay(id: string): boolean {
  return (COLLECTOR_ALIASES as readonly string[]).includes(id);
}
