/**
 * Presentation-only FE latch for factory3d.
 *
 * Holds packet / edge motion so PassPlan reduce and DetectRendezvous meets
 * read as joint releases — without rewriting scrub seq or inventing emits.
 * See docs/v2/factory3d/fe-latch.md.
 *
 * Parallel kind bays: the split node emits one located copy per kind bay;
 * expandSheetPlacements draws a packet copy on each until the collector merge.
 */

import type { OpenString } from "../types/openString.ts";
import type { FactoryEvent, ProjectedLocations } from "../types/index.ts";
import { COPY_ADVANCE_JUNCTION, SPLIT_COPY_JUNCTION } from "./plantBays.ts";

export type LatchMode = "off" | "rendezvous" | "on";

export interface SheetPlacement {
  meshId: string;
  sheetId: string;
  nodeId: string;
  isCopy?: boolean;
}

export interface LatchOptions {
  mode?: LatchMode | OpenString;
  rendezvousAtDetect?: boolean;
  cursorSeq?: number;
}

const STAGE_SPLIT = "split";
const SINK_IDS = new Set<string>(["Results", "MultiMarked", "Errors"]);

/** Human labels for the Latch footer control. */
export const LATCH_OPTION_HELP = Object.freeze({
  on: "Default: rendezvous hold + per-kind-bay sheet copies",
  off: "Raw scrub — packets follow located seq with no presentation holds",
  rendezvous: "Only hold sheets at detect until peer sheets enter detect",
});

/**
 * First detect-entry seq per sheet from located events up to cursor.
 */
export function firstDetectEntrySeqs(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): Record<string, number> {
  const first: Record<string, number> = {};
  for (const event of eventsUpTo || []) {
    if (event.kind !== "omr.file.process.located") continue;
    const bay = event.attrs?.bay;
    if (bay !== STAGE_SPLIT) continue;
    const sheetId = event.sheet_id;
    if (!sheetId || sheetId in first) continue;
    first[sheetId] = Number(event.seq || 0);
  }
  return first;
}

/**
 * Seq when the detect rendezvous cohort is complete (last peer enters detect).
 */
export function detectRendezvousReleaseSeq(
  firstDetect: Record<string, number> | null | undefined,
): number | null {
  const values = Object.values(firstDetect || {});
  if (values.length < 2) return null;
  return Math.max(...values);
}

/**
 * Kind bays currently holding a copy of the sheet: split-copy located events
 * accumulate until a later non-copy located / routed event merges them.
 */
export function splitCopyTracks(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  sheetId: string,
): string[] {
  let tracks: string[] = [];
  for (const event of eventsUpTo || []) {
    if (event.sheet_id !== sheetId) continue;
    const attrs = event.attrs || {};
    if (event.kind === "omr.file.process.located") {
      if (attrs.junction === SPLIT_COPY_JUNCTION) {
        if (attrs.bay && !tracks.includes(attrs.bay)) tracks.push(attrs.bay);
      } else if (attrs.junction === COPY_ADVANCE_JUNCTION) {
        tracks = tracks.map((bay) =>
          bay === attrs.from_bay ? (attrs.bay ?? bay) : bay,
        );
      } else tracks = [];
    } else if (event.kind === "omr.file.process.routed") tracks = [];
  }
  return tracks;
}

/**
 * Whether latch mode includes detect rendezvous holds.
 */
function latchIncludesRendezvous(mode: LatchMode | OpenString): boolean {
  return mode === "rendezvous" || mode === "on";
}

/**
 * Apply presentation latch to sheet→bay locations (copy; never mutates input).
 *
 * Detect rendezvous: until the last peer enters detect, keep earlier peers
 * visually at detect even if their true located bay already moved on.
 */
export function applyPresentationLatch(
  locations: ProjectedLocations,
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  opts: LatchOptions = {},
): ProjectedLocations {
  const mode = opts.mode || "off";
  if (!mode || mode === "off") return { ...locations };
  const out = { ...locations };
  const cursorSeq =
    opts.cursorSeq ??
    (eventsUpTo?.length ? Number(eventsUpTo[eventsUpTo.length - 1]!.seq || 0) : 0);

  if (latchIncludesRendezvous(mode) && opts.rendezvousAtDetect) {
    const firstDetect = firstDetectEntrySeqs(eventsUpTo);
    const releaseSeq = detectRendezvousReleaseSeq(firstDetect);
    if (releaseSeq != null && cursorSeq < releaseSeq) {
      for (const [sheetId, firstSeq] of Object.entries(firstDetect)) {
        if (firstSeq >= releaseSeq) continue;
        const bay = out[sheetId];
        if (!bay || bay === STAGE_SPLIT) continue;
        if (SINK_IDS.has(bay)) continue;
        out[sheetId] = STAGE_SPLIT;
      }
    }
  }

  return out;
}

/**
 * Expand sheet→bay into mesh placements. While split copies are out, the
 * primary packet rides the first kind bay and one copy rides each other;
 * after the collector merge only the primary continues.
 */
export function expandSheetPlacements(
  locations: ProjectedLocations | null | undefined,
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): SheetPlacement[] {
  const placements: SheetPlacement[] = [];
  for (const [sheetId, nodeId] of Object.entries(locations || {})) {
    const tracks = SINK_IDS.has(nodeId) ? [] : splitCopyTracks(eventsUpTo, sheetId);
    if (!tracks.length) {
      placements.push({ meshId: sheetId, sheetId, nodeId, isCopy: false });
      continue;
    }
    tracks.forEach((trackId, index) => {
      placements.push({
        meshId: index === 0 ? sheetId : `copy:${sheetId}:${trackId}`,
        sheetId,
        nodeId: trackId,
        isCopy: index > 0,
      });
    });
  }
  return placements;
}

/**
 * Occupancy counts from presentation placements (includes track copies).
 */
export function occupancyFromPlacements(
  placements: readonly SheetPlacement[] | null | undefined,
): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const place of placements || []) {
    counts[place.nodeId] = (counts[place.nodeId] || 0) + 1;
  }
  return counts;
}

/**
 * Edge streams stay visible on parallel tracks (do not gate on reduce).
 * Kept for API stability; latch no longer hides track tokens.
 */
export function filterEdgeStreamsForLatch<T>(
  tokens: T[] | null | undefined,
  _eventsUpTo?: readonly FactoryEvent[],
  _opts: LatchOptions = {},
): T[] {
  return tokens || [];
}
