/**
 * Coarse plant bays — mirrors Python ``src.core.run_log.plant_bays``.
 *
 * Belt: ingress → pp.* → detect → kind tracks → collector → [evaluate?] → chutes.
 * Evaluate is omitted only when the sample never reaches evaluate (no evaluation /
 * output_generation spans and no ``located`` bay=evaluate).
 */

export const STAGE_BAYS = Object.freeze({
  ingress: "ingress",
  detect: "detect",
  /** Merge bay after kind tracks (formerly fields / answers / interpret). */
  collector: "collector",
  /** @deprecated legacy merge id; normalize to collector */
  fields: "fields",
  /** @deprecated legacy merge id; normalize to collector */
  answers: "answers",
  /** @deprecated legacy merge id; normalize to collector */
  interpret: "interpret",
  evaluate: "evaluate",
});

export const KIND_TRACK_IDS = Object.freeze([
  "track.bubbles",
  "track.ocr",
  "track.barcode",
]);

export const COLLECTOR_ALIASES = Object.freeze([
  "collector",
  "fields",
  "answers",
  "interpret",
]);
/** @deprecated use COLLECTOR_ALIASES */
export const FIELDS_ALIASES = COLLECTOR_ALIASES;
/** @deprecated use COLLECTOR_ALIASES */
export const ANSWERS_ALIASES = COLLECTOR_ALIASES;

export const SINK_STATION_IDS = Object.freeze([
  "Results",
  "MultiMarked",
  "Errors",
]);

const DEFAULT_RULES = Object.freeze({
  no_move_kinds: ["omr.file.read_image", "omr.file.preprocessing"],
  preprocessor_prefix: "omr.file.preprocessor.",
  detect_exact: ["omr.file.template_alignment"],
  detect_prefixes: ["omr.file.detection"],
  interpret_prefixes: ["omr.file.interpretation"],
  evaluate_prefixes: ["omr.file.evaluation", "omr.file.output_generation"],
});

/** @param {object|null|undefined} plantBays from bay_activity_host.json */
export function resolvePlantRules(plantBays) {
  return {
    no_move_kinds: plantBays?.no_move_kinds || DEFAULT_RULES.no_move_kinds,
    preprocessor_prefix:
      plantBays?.preprocessor_prefix || DEFAULT_RULES.preprocessor_prefix,
    detect_exact: plantBays?.detect_exact || DEFAULT_RULES.detect_exact,
    detect_prefixes:
      plantBays?.detect_prefixes || DEFAULT_RULES.detect_prefixes,
    interpret_prefixes:
      plantBays?.interpret_prefixes || DEFAULT_RULES.interpret_prefixes,
    evaluate_prefixes:
      plantBays?.evaluate_prefixes || DEFAULT_RULES.evaluate_prefixes,
  };
}

/**
 * True when the plant should show the evaluate bay.
 *
 * Matches emit: sheets locate to evaluate for output_generation even when
 * evaluation.json is missing (no ``omr.file.evaluation*`` spans).
 */
export function sampleHasEvaluation(events) {
  return (events || []).some((event) => {
    const kind = String(event.kind || "");
    if (kind.startsWith("omr.file.evaluation")) return true;
    if (kind.startsWith("omr.file.output_generation")) return true;
    if (kind === "omr.file.process.located") {
      return locatedBay(event) === STAGE_BAYS.evaluate;
    }
    return false;
  });
}

export function isCollectorBay(bayId) {
  return COLLECTOR_ALIASES.includes(String(bayId || ""));
}

/** @deprecated use isCollectorBay */
export function isFieldsBay(bayId) {
  return isCollectorBay(bayId);
}

/** @deprecated use isCollectorBay */
export function isAnswersBay(bayId) {
  return isCollectorBay(bayId);
}

export function normalizeCollectorBay(bayId) {
  return isCollectorBay(bayId) ? STAGE_BAYS.collector : bayId;
}

/** @deprecated use normalizeCollectorBay */
export function normalizeFieldsBay(bayId) {
  return normalizeCollectorBay(bayId);
}

/** @deprecated use normalizeCollectorBay */
export function normalizeAnswersBay(bayId) {
  return normalizeCollectorBay(bayId);
}

export function trackForKind(kind) {
  const k = String(kind || "");
  if (!k) return null;
  if (k.includes(".bubbles_threshold") || k.includes(".bubbles.")) {
    return "track.bubbles";
  }
  if (k.includes(".ocr")) return "track.ocr";
  if (k.includes(".barcode")) return "track.barcode";
  return null;
}

/**
 * @param {string} kind
 * @param {object|null|undefined} plantBays host plant_bays rules
 * @returns {string|null}
 */
export function bayForKind(kind, plantBays) {
  const rules = resolvePlantRules(plantBays);
  const noMove = new Set(rules.no_move_kinds);
  if (noMove.has(kind)) return null;
  const ppPrefix = rules.preprocessor_prefix;
  if (kind.startsWith(ppPrefix)) {
    return `pp.${kind.slice(ppPrefix.length).split(".")[0]}`;
  }
  const detectExact = new Set(rules.detect_exact);
  if (
    detectExact.has(kind) ||
    rules.detect_prefixes.some((prefix) => kind.startsWith(prefix))
  ) {
    return STAGE_BAYS.detect;
  }
  if (rules.interpret_prefixes.some((prefix) => kind.startsWith(prefix))) {
    if (
      kind === "omr.file.interpretation" ||
      kind.includes("threshold_calculation")
    ) {
      return STAGE_BAYS.collector;
    }
    return trackForKind(kind) || STAGE_BAYS.collector;
  }
  if (rules.evaluate_prefixes.some((prefix) => kind.startsWith(prefix))) {
    return STAGE_BAYS.evaluate;
  }
  return null;
}

/** Prefer attrs.bay on located events (Python ``located_bay``). */
export function locatedBay(event) {
  const attrs = event?.attrs;
  if (attrs && typeof attrs === "object" && attrs.bay) {
    return normalizeCollectorBay(String(attrs.bay));
  }
  return event?.bay ? normalizeCollectorBay(String(event.bay)) : null;
}

/** Ordered pp.* junction ids first seen in the trace. */
export function collectJunctionIds(eventList) {
  const ids = [];
  const seen = new Set();
  for (const event of eventList || []) {
    const kind = event.kind || "";
    let bay = null;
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
 * @param {string[]} junctionIds
 * @param {{ includeEvaluate?: boolean }} options
 */
export function mainChainIds(junctionIds, { includeEvaluate = false } = {}) {
  const chain = [
    STAGE_BAYS.ingress,
    ...(junctionIds || []),
    STAGE_BAYS.detect,
    STAGE_BAYS.collector,
  ];
  if (includeEvaluate) chain.push(STAGE_BAYS.evaluate);
  return chain;
}

/** Wall panels that mirror bay_activity strategies. */
export function wallBayIds({ includeEvaluate = false } = {}) {
  const ids = [STAGE_BAYS.detect, STAGE_BAYS.collector];
  if (includeEvaluate) ids.push(STAGE_BAYS.evaluate);
  return ids;
}

/** Divert hub sits after the last scoring-stage bay (evaluate or collector). */
export function divertAnchorBayId({ includeEvaluate = false } = {}) {
  return includeEvaluate ? STAGE_BAYS.evaluate : STAGE_BAYS.collector;
}
