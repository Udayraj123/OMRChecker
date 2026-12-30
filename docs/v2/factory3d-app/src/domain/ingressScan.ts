/**
 * Ingress flatbed scan hold — presentation only.
 * One full beam sweep must finish before a sheet is allowed to leave ingress
 * in the plant view (scrub seek jumps skip the hold).
 */

import type { ProjectedLocations } from "../types/index.ts";

export const INGRESS_SCAN_MS = 1400;

export interface IngressScanState {
  t0: number;
  done: boolean;
}

export interface IngressScanOptions {
  now: number;
  cursorSeq: number;
  prevCursorSeq: number;
  playing: boolean;
  scanMs?: number;
}

export interface IngressScanResult {
  locations: ProjectedLocations;
  scanningSheetIds: string[];
  beamT: number;
}

export function applyIngressScanHold(
  truthLocations: ProjectedLocations | null | undefined,
  scanBySheet: Map<string, IngressScanState>,
  {
    now,
    cursorSeq,
    prevCursorSeq,
    playing,
    scanMs = INGRESS_SCAN_MS,
  }: IngressScanOptions,
): IngressScanResult {
  const locations = { ...(truthLocations || {}) };
  const seekJump =
    prevCursorSeq >= 0 && Math.abs(Number(cursorSeq) - Number(prevCursorSeq)) > 1;
  const enforceHold = playing || !seekJump;

  const live = new Set(Object.keys(locations));
  for (const sheetId of [...scanBySheet.keys()]) {
    if (!live.has(sheetId)) scanBySheet.delete(sheetId);
  }

  if (!enforceHold) {
    for (const [sheetId, bay] of Object.entries(locations)) {
      if (bay === "ingress") {
        if (!scanBySheet.has(sheetId)) {
          scanBySheet.set(sheetId, { t0: now, done: false });
        }
      } else {
        scanBySheet.set(sheetId, { t0: now, done: true });
      }
    }
    return { locations, scanningSheetIds: [], beamT: 0 };
  }

  const scanningSheetIds: string[] = [];
  let beamT = 0;

  for (const [sheetId, bay] of Object.entries(locations)) {
    let state = scanBySheet.get(sheetId);
    if (bay === "ingress") {
      if (!state || state.done) {
        state = { t0: now, done: false };
        scanBySheet.set(sheetId, state);
      }
      const age = now - state.t0;
      if (age < scanMs) {
        scanningSheetIds.push(sheetId);
        beamT = Math.max(beamT, Math.min(1, age / scanMs));
      } else {
        state.done = true;
      }
      continue;
    }

    // Truth already left ingress — hold visually until one sweep completes.
    if (!state) {
      state = { t0: now, done: false };
      scanBySheet.set(sheetId, state);
    }
    if (!state.done) {
      const age = now - state.t0;
      if (age < scanMs) {
        locations[sheetId] = "ingress";
        scanningSheetIds.push(sheetId);
        beamT = Math.max(beamT, Math.min(1, age / scanMs));
      } else {
        state.done = true;
      }
    }
  }

  return { locations, scanningSheetIds, beamT };
}

/**
 * Beam Z offset for a 0..1 sweep progress.
 * @param depth station depth
 */
export function ingressBeamTravel(t: number, depth: number): number {
  const travel = depth * 0.55;
  const u = Math.max(0, Math.min(1, t));
  return -travel * 0.35 + travel * u;
}
