/**
 * Coarse plant bays — mirrors Python ``src.core.run_log.plant_bays``.
 *
 * Belt: ingress → pp.* → split → kind bays → collector → [evaluate?] → chutes.
 * Evaluate is omitted when no sheet is scored (no evaluation spans and no
 * ``located`` bay=evaluate).
 */

import type { FactoryEvent } from "../types/index.ts";

export const STAGE_BAYS = Object.freeze({
  ingress: "ingress",
  /** Template alignment, then one copy of the sheet to each kind bay. */
  split: "split",
  /** Merge bay after the kind bays. */
  collector: "collector",
  evaluate: "evaluate",
});

/** Kind bays between the split and the collector (bubbles has two stages). */
export const BUBBLES_DETECT_BAY = "track.bubbles_detect";
export const BUBBLES_INTERPRET_BAY = "track.bubbles_interpret";
export const OCR_BAY = "track.ocr";
export const BARCODE_BAY = "track.barcode";
export const KIND_TRACK_IDS: readonly string[] = Object.freeze([
  BUBBLES_DETECT_BAY,
  BUBBLES_INTERPRET_BAY,
  OCR_BAY,
  BARCODE_BAY,
]);
/** Bays that receive a sheet copy from the split; the rest are advanced to. */
export const SPLIT_ENTRY_TRACK_IDS: readonly string[] = Object.freeze([
  BUBBLES_DETECT_BAY,
  OCR_BAY,
  BARCODE_BAY,
]);
/** Bay a copy moves to next; bays absent here hand over to the collector. */
export const NEXT_TRACK_AFTER: Readonly<Record<string, string>> = Object.freeze({
  [BUBBLES_DETECT_BAY]: BUBBLES_INTERPRET_BAY,
});
/** ``located`` junctions of the per-kind sheet copies (mirrors Python). */
export const SPLIT_COPY_JUNCTION = "split_copy";
export const COPY_ADVANCE_JUNCTION = "copy_advance";

/** Where a bay hands its copy next: its follow-up bay, else the collector. */
export function nextBayAfter(bayId: string): string {
  return NEXT_TRACK_AFTER[bayId] || STAGE_BAYS.collector;
}

/** True for the bays that read text rather than bubbles. */
export function isTextBay(bayId: string | null | undefined): boolean {
  return bayId === OCR_BAY || bayId === BARCODE_BAY;
}

export const SINK_STATION_IDS = Object.freeze([
  "Results",
  "MultiMarked",
  "Errors",
] as const);

/** `plant_bays` rules of the bay-activity host bundle. */
export interface PlantBayRules {
  no_move_kinds: readonly string[];
  preprocessor_prefix: string;
  detect_exact: readonly string[];
  detect_prefixes: readonly string[];
  interpret_prefixes: readonly string[];
  evaluate_prefixes: readonly string[];
}

const DEFAULT_RULES: Readonly<PlantBayRules> = Object.freeze({
  no_move_kinds: ["omr.file.read_image", "omr.file.preprocessing"],
  preprocessor_prefix: "omr.file.preprocessor.",
  detect_exact: ["omr.file.template_alignment"],
  detect_prefixes: ["omr.file.detection"],
  interpret_prefixes: ["omr.file.interpretation"],
  evaluate_prefixes: ["omr.file.evaluation"],
});

function resolvePlantRules(
  plantBays: Partial<PlantBayRules> | null | undefined,
): PlantBayRules {
  return {
    no_move_kinds: plantBays?.no_move_kinds || DEFAULT_RULES.no_move_kinds,
    preprocessor_prefix:
      plantBays?.preprocessor_prefix || DEFAULT_RULES.preprocessor_prefix,
    detect_exact: plantBays?.detect_exact || DEFAULT_RULES.detect_exact,
    detect_prefixes: plantBays?.detect_prefixes || DEFAULT_RULES.detect_prefixes,
    interpret_prefixes:
      plantBays?.interpret_prefixes || DEFAULT_RULES.interpret_prefixes,
    evaluate_prefixes: plantBays?.evaluate_prefixes || DEFAULT_RULES.evaluate_prefixes,
  };
}

/**
 * True when the plant should show the evaluate bay: some sheet was scored.
 */
export function sampleHasEvaluation(
  events: readonly FactoryEvent[] | null | undefined,
): boolean {
  return (events || []).some((event) => {
    const kind = String(event.kind || "");
    if (kind.startsWith("omr.file.evaluation")) return true;
    if (kind === "omr.file.process.located") {
      return locatedBay(event) === STAGE_BAYS.evaluate;
    }
    return false;
  });
}

export function isCollectorBay(bayId: string | null | undefined): boolean {
  return bayId === STAGE_BAYS.collector;
}

/** The bay where bubbles are interpreted: threshold plots, flipbook and room. */
export function isBubblesInterpretBay(bayId: string | null | undefined): boolean {
  return bayId === BUBBLES_INTERPRET_BAY;
}

export function isKindBay(bayId: string | null | undefined): boolean {
  return bayId != null && KIND_TRACK_IDS.includes(bayId);
}

export function trackForKind(kind: string | null | undefined): string | null {
  const k = String(kind || "");
  if (!k) return null;
  if (k.includes(".bubbles_threshold") || k.includes(".bubbles.")) {
    return k.startsWith("omr.file.interpretation")
      ? BUBBLES_INTERPRET_BAY
      : BUBBLES_DETECT_BAY;
  }
  if (k.includes(".ocr")) return OCR_BAY;
  if (k.includes(".barcode")) return BARCODE_BAY;
  return null;
}

/**
 * @param plantBays host plant_bays rules
 */
export function bayForKind(
  kind: string,
  plantBays?: Partial<PlantBayRules> | null,
): string | null {
  const rules = resolvePlantRules(plantBays);
  const noMove = new Set(rules.no_move_kinds);
  if (noMove.has(kind)) return null;
  const ppPrefix = rules.preprocessor_prefix;
  if (kind.startsWith(ppPrefix)) {
    return `pp.${kind.slice(ppPrefix.length).split(".")[0]}`;
  }
  if (new Set(rules.detect_exact).has(kind)) return STAGE_BAYS.split;
  if (rules.detect_prefixes.some((prefix) => kind.startsWith(prefix))) {
    return trackForKind(kind) || STAGE_BAYS.split;
  }
  if (rules.interpret_prefixes.some((prefix) => kind.startsWith(prefix))) {
    return kind === "omr.file.interpretation"
      ? STAGE_BAYS.collector
      : trackForKind(kind) || STAGE_BAYS.collector;
  }
  if (rules.evaluate_prefixes.some((prefix) => kind.startsWith(prefix))) {
    return STAGE_BAYS.evaluate;
  }
  return null;
}

/** Prefer attrs.bay on located events (Python ``located_bay``). */
export function locatedBay(event: FactoryEvent | null | undefined): string | null {
  const attrs = event?.attrs;
  if (attrs && typeof attrs === "object" && attrs.bay) {
    return String(attrs.bay);
  }
  return event?.bay ? String(event.bay) : null;
}

/** Ordered pp.* junction ids first seen in the trace. */
export function collectJunctionIds(
  eventList: readonly FactoryEvent[] | null | undefined,
): string[] {
  const ids: string[] = [];
  const seen = new Set<string>();
  for (const event of eventList || []) {
    const kind = event.kind || "";
    let bay: string | null = null;
    if (kind === "omr.file.process.located") {
      bay = locatedBay(event);
    } else if (kind.startsWith("omr.file.preprocessor.")) {
      bay = `pp.${kind.replace(/^omr\.file\.preprocessor\./, "").split(".")[0]}`;
    }
    if (!bay || !bay.startsWith("pp.") || seen.has(bay)) continue;
    seen.add(bay);
    ids.push(bay);
  }
  return ids;
}

/**
 * Main belt stations for this sample (evaluate only when evaluation ran).
 * Kind tracks are placed off-axis by the playground; collector is the merge.
 */
export function mainChainIds(
  junctionIds: readonly string[] | null | undefined,
  { includeEvaluate = false }: { includeEvaluate?: boolean } = {},
): string[] {
  const chain: string[] = [
    STAGE_BAYS.ingress,
    ...(junctionIds || []),
    STAGE_BAYS.split,
    STAGE_BAYS.collector,
  ];
  if (includeEvaluate) chain.push(STAGE_BAYS.evaluate);
  return chain;
}

/**
 * Wall panels that mirror bay_activity strategies: the kind bays in use, the
 * collector merge and (when scored) evaluate.
 */
export function wallBayIds({
  includeEvaluate = false,
  kindTracks = [],
}: {
  includeEvaluate?: boolean;
  kindTracks?: readonly string[];
} = {}): string[] {
  const ids: string[] = [...kindTracks, STAGE_BAYS.collector];
  if (includeEvaluate) ids.push(STAGE_BAYS.evaluate);
  return ids;
}

/** Divert hub sits after the last scoring-stage bay (evaluate or collector). */
export function divertAnchorBayId({
  includeEvaluate = false,
}: { includeEvaluate?: boolean } = {}): string {
  return includeEvaluate ? STAGE_BAYS.evaluate : STAGE_BAYS.collector;
}

export function shortStationLabel(id: string) {
  if (id.startsWith("pp.")) return id.replace(/^pp\./, "").replace(/_/g, " ");
  if (id.startsWith("track.")) return id.replace(/^track\./, "");
  if (isCollectorBay(id)) return "collector";
  return id;
}
