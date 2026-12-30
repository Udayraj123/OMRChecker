// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Replay sheet locations through the events and return the earliest seq at which
 * `bayId` held the most sheets (`count` 0 when it never held one).
 */
import type { FactoryEvent, ProjectedLocations } from "../types/index.ts";

export function peakOccupancySeq(
  events: readonly FactoryEvent[],
  bayId: string,
  {
    locatedBay,
    bayForKind,
    fallbackSeq,
  }: {
    locatedBay: (event: FactoryEvent) => string | null;
    bayForKind: (kind: string) => string | null;
    fallbackSeq: number;
  },
): { seq: number; count: number } {
  let bestSeq = fallbackSeq;
  let bestCount = -1;
  const locations: ProjectedLocations = {};
  const explicit = new Set<string>();
  for (const event of events) {
    const seq = event.seq || 0;
    const kind = event.kind || "";
    const sheetId = event.sheet_id || "";
    if (kind === "omr.file.process" && event.status === "started" && sheetId) {
      locations[sheetId] = "ingress";
    } else if (kind === "omr.file.process.located") {
      const bay = locatedBay(event);
      if (bay && sheetId) {
        locations[sheetId] = bay;
        explicit.add(sheetId);
      }
    } else if (kind === "omr.file.process.routed") {
      const dest = event.destination || event.attrs?.destination || "Results";
      if (sheetId) {
        locations[sheetId] = dest;
        explicit.add(sheetId);
      }
    } else {
      const bay = bayForKind(kind);
      if (bay && sheetId && !explicit.has(sheetId)) {
        locations[sheetId] = bay;
      }
    }
    let count = 0;
    for (const nodeId of Object.values(locations)) {
      if (nodeId === bayId) count += 1;
    }
    if (count > bestCount) {
      bestCount = count;
      bestSeq = seq;
    }
  }
  return { seq: bestSeq, count: Math.max(bestCount, 0) };
}
