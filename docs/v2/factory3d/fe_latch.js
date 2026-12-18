/**
 * Presentation-only FE latch for factory3d.
 *
 * Holds packet / edge motion so PassPlan reduce and DetectRendezvous meets
 * read as joint releases — without rewriting scrub seq or inventing emits.
 * See docs/v2/factory3d/fe-latch.md.
 *
 * Parallel kind tracks: when bubbles + OCR (etc.) are both detecting for a
 * sheet, expandSheetPlacements puts a packet **copy** on each track; after
 * reduce / collector merge, only the primary sheet mesh continues.
 */

/** @typedef {"off" | "rendezvous" | "reduce" | "on"} LatchMode */

/** @typedef {{ meshId: string, sheetId: string, nodeId: string, isCopy?: boolean }} SheetPlacement */

const COLLECTOR_ALIASES = new Set([
  "collector",
  "fields",
  "answers",
  "interpret",
]);
/** @deprecated */
const FIELDS_ALIASES = COLLECTOR_ALIASES;
const SINK_IDS = new Set(["Results", "MultiMarked", "Errors"]);
const KIND_TRACK_ORDER = Object.freeze([
  "track.bubbles",
  "track.ocr",
  "track.barcode",
]);

/** Human labels for the Latch footer control. */
export const LATCH_OPTION_HELP = Object.freeze({
  on: "Default: rendezvous hold + reduce hold + parallel track copies",
  off: "Raw scrub — packets follow located seq with no presentation holds",
  rendezvous: "Only hold sheets at detect until peer sheets enter detect",
  reduce: "Only hold track→collector until threshold_calculation finishes",
});

/**
 * First detect-entry seq per sheet from located events up to cursor.
 * @param {Array<{kind?: string, sheet_id?: string, seq?: number, attrs?: Record<string, unknown>}>} eventsUpTo
 * @returns {Record<string, number>}
 */
export function firstDetectEntrySeqs(eventsUpTo) {
  /** @type {Record<string, number>} */
  const first = {};
  for (const event of eventsUpTo || []) {
    if (event.kind !== "omr.file.process.located") continue;
    const bay = event.attrs && event.attrs.bay;
    if (bay !== "detect") continue;
    const sheetId = event.sheet_id;
    if (!sheetId || sheetId in first) continue;
    first[sheetId] = Number(event.seq || 0);
  }
  return first;
}

/**
 * Seq when the detect rendezvous cohort is complete (last peer enters detect).
 * @param {Record<string, number>} firstDetect
 * @returns {number | null}
 */
export function detectRendezvousReleaseSeq(firstDetect) {
  const values = Object.values(firstDetect || {});
  if (values.length < 2) return null;
  return Math.max(...values);
}

/**
 * Per-sheet reduce (threshold_calculation) finished seq.
 * @param {Array<{kind?: string, sheet_id?: string, seq?: number, status?: string}>} eventsUpTo
 * @returns {Record<string, number>}
 */
export function reduceFinishedSeqs(eventsUpTo) {
  /** @type {Record<string, number>} */
  const done = {};
  for (const event of eventsUpTo || []) {
    const kind = event.kind || "";
    if (!kind.includes("threshold_calculation")) continue;
    if (event.status !== "finished") continue;
    const sheetId = event.sheet_id;
    if (!sheetId) continue;
    done[sheetId] = Number(event.seq || 0);
  }
  return done;
}

/**
 * @param {string} kind
 * @returns {string | null}
 */
function trackForKind(kind) {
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
 * Kind tracks that have activity for this sheet before reduce finishes.
 * Used to fan sheet packet copies onto bubbles + OCR in parallel.
 *
 * @param {Array<object>} eventsUpTo
 * @param {string} sheetId
 * @returns {string[]}
 */
export function activeDetectingTracks(eventsUpTo, sheetId) {
  const reduceDone = reduceFinishedSeqs(eventsUpTo)[sheetId];
  const tracks = new Set();
  let sawLocatedTrack = false;
  for (const event of eventsUpTo || []) {
    if (event.sheet_id !== sheetId) continue;
    const seq = Number(event.seq || 0);
    if (reduceDone != null && seq > reduceDone) continue;
    if (event.kind === "omr.file.process.located") {
      const bay = event.attrs && event.attrs.bay;
      if (typeof bay === "string" && bay.startsWith("track.")) {
        tracks.add(bay);
        sawLocatedTrack = true;
      }
    }
  }
  // Older ndjson: infer tracks from kind strings when no located track bays.
  if (!sawLocatedTrack) {
    for (const event of eventsUpTo || []) {
      if (event.sheet_id !== sheetId) continue;
      const seq = Number(event.seq || 0);
      if (reduceDone != null && seq > reduceDone) continue;
      const track = trackForKind(event.kind || "");
      if (track) tracks.add(track);
    }
  }
  return KIND_TRACK_ORDER.filter((id) => tracks.has(id));
}

/**
 * Whether latch mode includes detect rendezvous holds.
 * @param {LatchMode | string} mode
 */
export function latchIncludesRendezvous(mode) {
  return mode === "rendezvous" || mode === "on";
}

/**
 * Whether latch mode includes reduce-barrier holds.
 * @param {LatchMode | string} mode
 */
export function latchIncludesReduce(mode) {
  return mode === "reduce" || mode === "on";
}

/**
 * Apply presentation latch to sheet→bay locations (copy; never mutates input).
 *
 * Detect rendezvous: until the last peer enters detect, keep earlier peers
 * visually at detect even if their true located bay already moved on.
 *
 * Reduce hold is applied in expandSheetPlacements (fan onto parallel tracks
 * instead of pinning to a single preferred track).
 *
 * @param {Record<string, string>} locations
 * @param {Array<object>} eventsUpTo
 * @param {{ mode?: LatchMode | string, rendezvousAtDetect?: boolean, cursorSeq?: number }} [opts]
 * @returns {Record<string, string>}
 */
export function applyPresentationLatch(locations, eventsUpTo, opts = {}) {
  const mode = opts.mode || "off";
  if (!mode || mode === "off") return { ...locations };
  const out = { ...locations };
  const cursorSeq =
    opts.cursorSeq ??
    (eventsUpTo && eventsUpTo.length
      ? Number(eventsUpTo[eventsUpTo.length - 1].seq || 0)
      : 0);

  if (latchIncludesRendezvous(mode) && opts.rendezvousAtDetect) {
    const firstDetect = firstDetectEntrySeqs(eventsUpTo);
    const releaseSeq = detectRendezvousReleaseSeq(firstDetect);
    if (releaseSeq != null && cursorSeq < releaseSeq) {
      for (const [sheetId, firstSeq] of Object.entries(firstDetect)) {
        if (firstSeq >= releaseSeq) continue;
        const bay = out[sheetId];
        if (!bay || bay === "detect") continue;
        if (SINK_IDS.has(bay)) continue;
        out[sheetId] = "detect";
      }
    }
  }

  return out;
}

/**
 * Expand sheet→bay into mesh placements. When multiple kind tracks are
 * detecting, one primary packet + copies sit on each track; after merge,
 * only the primary continues at fields / evaluate / chutes.
 *
 * @param {Record<string, string>} locations
 * @param {Array<object>} eventsUpTo
 * @param {{ mode?: LatchMode | string }} [opts]
 * @returns {SheetPlacement[]}
 */
export function expandSheetPlacements(locations, eventsUpTo, opts = {}) {
  const mode = opts.mode || "off";
  const reduceDoneMap = reduceFinishedSeqs(eventsUpTo);
  /** @type {SheetPlacement[]} */
  const placements = [];

  for (const [sheetId, nodeId] of Object.entries(locations || {})) {
    const reduceDone = reduceDoneMap[sheetId];
    const tracks = activeDetectingTracks(eventsUpTo, sheetId);
    const atSink = SINK_IDS.has(nodeId);
    const atFields = FIELDS_ALIASES.has(nodeId);
    const holdPreMerge =
      latchIncludesReduce(mode) && atFields && reduceDone == null;
    const onTrack = String(nodeId || "").startsWith("track.");

    // Fan when several tracks are live and we have not yet committed to fields
    // after reduce (or latch is holding the merge).
    const shouldFan =
      tracks.length > 1 &&
      !atSink &&
      nodeId !== "evaluate" &&
      (onTrack || holdPreMerge || (atFields && reduceDone == null));

    if (shouldFan) {
      tracks.forEach((trackId, index) => {
        placements.push({
          meshId: index === 0 ? sheetId : `copy:${sheetId}:${trackId}`,
          sheetId,
          nodeId: trackId,
          isCopy: index > 0,
        });
      });
      continue;
    }

    if (holdPreMerge) {
      const holdBay = tracks[0] || "detect";
      placements.push({ meshId: sheetId, sheetId, nodeId: holdBay });
      continue;
    }

    placements.push({ meshId: sheetId, sheetId, nodeId, isCopy: false });
  }

  return placements;
}

/**
 * Occupancy counts from presentation placements (includes track copies).
 * @param {SheetPlacement[]} placements
 * @returns {Record<string, number>}
 */
export function occupancyFromPlacements(placements) {
  /** @type {Record<string, number>} */
  const counts = {};
  for (const place of placements || []) {
    const key = COLLECTOR_ALIASES.has(place.nodeId)
      ? "collector"
      : place.nodeId;
    counts[key] = (counts[key] || 0) + 1;
  }
  return counts;
}

/**
 * Edge streams stay visible on parallel tracks (do not gate on reduce).
 * Kept for API stability; latch no longer hides track tokens.
 * @param {Array<object>} tokens
 */
export function filterEdgeStreamsForLatch(tokens, _eventsUpTo, _opts = {}) {
  return tokens || [];
}
