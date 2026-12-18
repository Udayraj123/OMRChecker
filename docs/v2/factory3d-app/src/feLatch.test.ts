/**
 * FE latch parallel presentation — graduated from tmp_verify_latch_parallel.mjs.
 * Synthetic fan is pure; UPSC golden reads committed factory NDJSON.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  activeDetectingTracks,
  applyPresentationLatch,
  detectRendezvousReleaseSeq,
  expandSheetPlacements,
  firstDetectEntrySeqs,
} from "@factory3d/fe_latch.js";

const samplesRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../samples/factory",
);

function loadNdjson(fileName: string): Record<string, unknown>[] {
  const text = readFileSync(path.join(samplesRoot, fileName), "utf8");
  return text
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line: string) => JSON.parse(line) as Record<string, unknown>);
}

function latestLocations(
  eventsUpTo: Record<string, unknown>[],
): Record<string, string> {
  const loc: Record<string, string> = {};
  for (const event of eventsUpTo) {
    const sheetId = event.sheet_id;
    if (event.kind !== "omr.file.process.located" || typeof sheetId !== "string")
      continue;
    const attrs = event.attrs as { bay?: string } | undefined;
    const bay = attrs?.bay;
    if (typeof bay === "string" && !bay.startsWith("pp.")) {
      loc[sheetId] = bay;
    }
  }
  return loc;
}

describe("fe_latch parallel presentation", () => {
  it("fans synthetic bubbles+OCR onto parallel track placements", () => {
    const sheetId = "sheet-parallel.jpg";
    const events = [
      {
        kind: "omr.file.detection.bubbles_threshold",
        status: "finished",
        sheet_id: sheetId,
        field_id: "q1",
        seq: 10,
        attrs: { bubble_means: [1, 2], phase: "detect" },
      },
      {
        kind: "omr.file.detection.ocr",
        status: "finished",
        sheet_id: sheetId,
        field_id: "OCR_Booklet_No",
        seq: 11,
        attrs: { detected_text: "AB", phase: "detect" },
      },
      {
        kind: "omr.file.process.located",
        status: "finished",
        sheet_id: sheetId,
        seq: 12,
        attrs: { bay: "collector" },
      },
    ];
    const tracks = activeDetectingTracks(events, sheetId);
    expect(tracks).toEqual(expect.arrayContaining(["track.bubbles", "track.ocr"]));
    const placements = expandSheetPlacements({ [sheetId]: "collector" }, events, {
      mode: "on",
    });
    expect(placements).toHaveLength(2);
    expect(placements.map((place: { nodeId: string }) => place.nodeId).sort()).toEqual([
      "track.bubbles",
      "track.ocr",
    ]);
    expect(placements.some((place: { isCopy?: boolean }) => place.isCopy)).toBe(true);
  });

  it("holds UPSC-mock sheets at detect until rendezvous release", () => {
    const events = loadNdjson("community__UPSC-mock.ndjson");
    const start = events.find(
      (event) => event.kind === "omr.directory.process" && event.status === "started",
    );
    expect(start).toBeTruthy();
    const workers = Number(start?.max_parallel_workers || 1);
    expect(workers).toBeGreaterThanOrEqual(2);
    expect(Boolean(start?.rendezvous_at_detect)).toBe(true);

    const firstDetect = firstDetectEntrySeqs(events);
    const sheetIds = Object.keys(firstDetect);
    expect(sheetIds).toHaveLength(workers);
    const releaseSeq = detectRendezvousReleaseSeq(firstDetect);
    expect(releaseSeq).not.toBeNull();

    const atRelease = events.filter((event) => Number(event.seq) <= Number(releaseSeq));
    const latched = applyPresentationLatch(latestLocations(atRelease), atRelease, {
      mode: "on",
      rendezvousAtDetect: true,
      cursorSeq: Number(atRelease.at(-1)?.seq || 0),
    });
    expect(sheetIds.every((id) => latched[id] === "detect")).toBe(true);

    const beforeRelease = events.filter(
      (event) => Number(event.seq) < Number(releaseSeq),
    );
    const latchedBefore = applyPresentationLatch(
      latestLocations(beforeRelease),
      beforeRelease,
      {
        mode: "on",
        rendezvousAtDetect: true,
        cursorSeq: Number(beforeRelease.at(-1)?.seq || 0),
      },
    );
    const entered = sheetIds.filter(
      (id) => Number(firstDetect[id]) < Number(releaseSeq),
    );
    for (const id of entered) {
      expect(latchedBefore[id]).toBe("detect");
    }
  });
});
