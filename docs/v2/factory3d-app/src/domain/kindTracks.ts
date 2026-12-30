/**
 * Parallel kind tracks (bubbles / OCR / barcode) → collector merge.
 * Edge streams carry detected strings when events expose them.
 */

import type { FactoryEvent } from "../types/index.ts";
import {
  BARCODE_BAY,
  BUBBLES_DETECT_BAY,
  BUBBLES_INTERPRET_BAY,
  KIND_TRACK_IDS,
  OCR_BAY,
  isTextBay,
  trackForKind,
} from "./plantBays.ts";

export interface TrackMeta {
  label: string;
  color: number;
}

export interface DetectedToken {
  track: string;
  text: string;
  fieldId: string | null;
  sheetId: string | null;
  seq: number;
}

const TRACK_META: Readonly<Record<string, TrackMeta>> = Object.freeze({
  [BUBBLES_DETECT_BAY]: { label: "bubbles detect", color: 0x38bdf8 },
  [BUBBLES_INTERPRET_BAY]: { label: "bubbles interpret", color: 0x38bdf8 },
  [OCR_BAY]: {
    label: "OCR",
    color: 0xfbbf24,
  },
  [BARCODE_BAY]: {
    label: "barcode",
    color: 0xf472b6,
  },
});

/**
 * Which kind tracks this run actually uses.
 * Prefer ``located`` ``attrs.bay=track.*`` (Python emit); fall back to kind
 * strings for older ndjson that never marked track bays.
 */
export function collectPresentKindTracks(
  events: readonly FactoryEvent[] | null | undefined,
): string[] {
  const present = new Set<string>();
  let sawLocatedTrack = false;
  for (const event of events || []) {
    if (event.kind === "omr.file.process.located") {
      const bay = event.attrs?.bay;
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
function extractDetectedString(
  event: FactoryEvent | null | undefined,
): DetectedToken | null {
  if (event?.status !== "finished") return null;
  const kind = String(event.kind || "");
  const attrs = event.attrs || {};
  const track = trackForKind(kind);
  if (!track) return null;
  // Prefer interpretation leaves for answers; detection may only have means.
  const isInterpret = kind.startsWith("omr.file.interpretation.");
  const isDetectText = kind.startsWith("omr.file.detection.") && isTextBay(track);
  if (!isInterpret && !isDetectText) return null;

  let text: string | null = null;
  if (track === BUBBLES_INTERPRET_BAY) {
    if (attrs.value == null || attrs.value === "") return null;
    text = String(attrs.value);
  } else if (attrs.detected_text != null && String(attrs.detected_text).length) {
    text = String(attrs.detected_text);
  } else if (attrs.value != null && String(attrs.value).length) {
    // Interpretation produce leaves often carry the string on ``value``.
    text = String(attrs.value);
  } else if (isTextBay(track)) {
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
export function collectFieldStringStreams(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  { limit = 12 }: { limit?: number } = {},
): DetectedToken[] {
  const tokens: DetectedToken[] = [];
  for (const event of eventsUpTo || []) {
    const token = extractDetectedString(event);
    if (token) tokens.push(token);
  }
  return tokens.slice(-limit);
}

/** Occupancy helper: count finished kind-track leaves still “at” a track. */
export function trackOccupancy(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): Record<string, number> {
  const counts: Record<string, number> = Object.fromEntries(
    KIND_TRACK_IDS.map((id) => [id, 0]),
  );
  for (const event of eventsUpTo || []) {
    if (event.status !== "finished") continue;
    const track = trackForKind(event.kind);
    if (track) counts[track] = (counts[track] ?? 0) + 1;
  }
  return counts;
}

export function trackMeta(trackId: string): TrackMeta | null {
  return TRACK_META[trackId] || null;
}
