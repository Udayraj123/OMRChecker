/**
 * Parallel kind tracks (bubbles / OCR / barcode) → collector merge.
 * Edge streams carry detected strings when events expose them.
 */

export const KIND_TRACK_IDS = Object.freeze([
  "track.bubbles",
  "track.ocr",
  "track.barcode",
]);

export const COLLECTOR_BAY_ID = "collector";
/** @deprecated use COLLECTOR_BAY_ID */
export const FIELDS_BAY_ID = COLLECTOR_BAY_ID;
/** @deprecated use COLLECTOR_BAY_ID */
export const ANSWERS_BAY_ID = COLLECTOR_BAY_ID;
/** Older traces / host rules used fields / answers / interpret for the merge bay. */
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

const TRACK_META = Object.freeze({
  "track.bubbles": {
    label: "bubbles",
    color: 0x38bdf8,
    kindPrefixes: [
      "omr.file.interpretation.bubbles_threshold",
      "omr.file.detection.bubbles_threshold",
    ],
  },
  "track.ocr": {
    label: "OCR",
    color: 0xfbbf24,
    kindPrefixes: ["omr.file.interpretation.ocr", "omr.file.detection.ocr"],
  },
  "track.barcode": {
    label: "barcode",
    color: 0xf472b6,
    kindPrefixes: [
      "omr.file.interpretation.barcode",
      "omr.file.detection.barcode",
    ],
  },
});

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
  return isCollectorBay(bayId) ? COLLECTOR_BAY_ID : bayId;
}

/** @deprecated use normalizeCollectorBay */
export function normalizeFieldsBay(bayId) {
  return normalizeCollectorBay(bayId);
}

/** @deprecated use normalizeCollectorBay */
export function normalizeAnswersBay(bayId) {
  return normalizeCollectorBay(bayId);
}

/** Map an interpretation/detection kind to a parallel track id, or null. */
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
 * Which kind tracks this run actually uses.
 * Prefer ``located`` ``attrs.bay=track.*`` (Python emit); fall back to kind
 * strings for older ndjson that never marked track bays.
 */
export function collectPresentKindTracks(events) {
  const present = new Set();
  let sawLocatedTrack = false;
  for (const event of events || []) {
    if (event.kind === "omr.file.process.located") {
      const bay = event.attrs && event.attrs.bay;
      if (typeof bay === "string" && bay.startsWith("track.")) {
        present.add(bay);
        sawLocatedTrack = true;
      }
    }
  }
  if (!sawLocatedTrack) {
    for (const event of events || []) {
      const track = trackForKind(event.kind);
      if (track) present.add(track);
    }
  }
  return KIND_TRACK_IDS.filter((id) => present.has(id));
}

/**
 * Pull a display string from a finished field event when attrs allow.
 * Bubbles → ``value`` (answer label); OCR/barcode → ``detected_text``.
 */
export function extractDetectedString(event) {
  if (!event || event.status !== "finished") return null;
  const kind = String(event.kind || "");
  const attrs = event.attrs || {};
  const track = trackForKind(kind);
  if (!track) return null;
  // Prefer interpretation leaves for answers; detection may only have means.
  const isInterpret = kind.startsWith("omr.file.interpretation.");
  const isDetectText =
    kind.startsWith("omr.file.detection.") &&
    (track === "track.ocr" || track === "track.barcode");
  if (!isInterpret && !isDetectText) return null;

  let text = null;
  if (track === "track.bubbles") {
    if (attrs.value == null || attrs.value === "") return null;
    text = String(attrs.value);
  } else if (
    attrs.detected_text != null &&
    String(attrs.detected_text).length
  ) {
    text = String(attrs.detected_text);
  } else if (attrs.value != null && String(attrs.value).length) {
    // Interpretation produce leaves often carry the string on ``value``.
    text = String(attrs.value);
  } else if (track === "track.ocr" || track === "track.barcode") {
    // Empty / failed read — still fly a void marker so the OCR lane is visible.
    text = "∅";
  } else {
    return null;
  }
  return {
    track,
    text: text.slice(0, 24),
    fieldId: event.field_id || attrs.field_id || null,
    sheetId: event.sheet_id || null,
    seq: event.seq || 0,
  };
}

/**
 * Recent detected strings for edge sprites into the collector.
 */
export function collectFieldStringStreams(eventsUpTo, { limit = 12 } = {}) {
  const tokens = [];
  for (const event of eventsUpTo || []) {
    const token = extractDetectedString(event);
    if (token) tokens.push(token);
  }
  return tokens.slice(-limit);
}

/** @deprecated use collectFieldStringStreams */
export const collectAnswerEdgeStreams = collectFieldStringStreams;

/** Occupancy helper: count finished kind-track leaves still “at” a track. */
export function trackOccupancy(eventsUpTo) {
  const counts = Object.fromEntries(KIND_TRACK_IDS.map((id) => [id, 0]));
  for (const event of eventsUpTo || []) {
    if (event.status !== "finished") continue;
    const track = trackForKind(event.kind);
    if (track) counts[track] += 1;
  }
  return counts;
}

export function trackMeta(trackId) {
  return TRACK_META[trackId] || null;
}
