/**
 * FE latch parallel presentation — graduated from tmp_verify_latch_parallel.mjs.
 * Synthetic fan is pure; UPSC golden reads committed factory NDJSON.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  applyPresentationLatch,
  detectRendezvousReleaseSeq,
  expandSheetPlacements,
  firstDetectEntrySeqs,
  splitCopyTracks,
} from "./domain/feLatch.ts";
import type { FactoryEvent } from "./types/index.ts";

const samplesRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../samples/factory",
);

function loadNdjson(fileName: string): FactoryEvent[] {
  const text = gunzipSync(
    readFileSync(path.join(samplesRoot, `${fileName}.gz`)),
  ).toString("utf8");
  return text
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line: string) => JSON.parse(line) as FactoryEvent);
}

function latestLocations(eventsUpTo: FactoryEvent[]): Record<string, string> {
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
  it("places one packet per split copy until the collector merge", () => {
    const sheetId = "sheet-parallel.jpg";
    const copy = (bay: string, seq: number) => ({
      kind: "omr.file.process.located",
      sheet_id: sheetId,
      seq,
      attrs: { bay, junction: "split_copy" },
    });
    const events = [copy("track.bubbles_detect", 10), copy("track.ocr", 11)];
    expect(splitCopyTracks(events, sheetId)).toEqual([
      "track.bubbles_detect",
      "track.ocr",
    ]);
    const placements = expandSheetPlacements({ [sheetId]: "split" }, events);
    expect(placements).toEqual([
      { meshId: sheetId, sheetId, nodeId: "track.bubbles_detect", isCopy: false },
      {
        meshId: `copy:${sheetId}:track.ocr`,
        sheetId,
        nodeId: "track.ocr",
        isCopy: true,
      },
    ]);

    const merged = [
      ...events,
      {
        kind: "omr.file.process.located",
        sheet_id: sheetId,
        seq: 12,
        attrs: { bay: "collector", junction: "collector_assembled" },
      },
    ];
    expect(splitCopyTracks(merged, sheetId)).toEqual([]);
    expect(expandSheetPlacements({ [sheetId]: "collector" }, merged)).toHaveLength(1);
  });

  it("moves a copy on to its next bay when the copy advances", () => {
    const sheetId = "sheet-advance.jpg";
    const located = (seq: number, attrs: Record<string, string>) => ({
      kind: "omr.file.process.located",
      sheet_id: sheetId,
      seq,
      attrs,
    });
    const events = [
      located(1, { bay: "track.bubbles_detect", junction: "split_copy" }),
      located(2, { bay: "track.ocr", junction: "split_copy" }),
      located(3, {
        bay: "track.bubbles_interpret",
        from_bay: "track.bubbles_detect",
        junction: "copy_advance",
      }),
    ];
    expect(splitCopyTracks(events, sheetId)).toEqual([
      "track.bubbles_interpret",
      "track.ocr",
    ]);
  });

  it("holds UPSC-mock sheets at the split until rendezvous release", () => {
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
    expect(sheetIds.every((id) => latched[id] === "split")).toBe(true);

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
      expect(latchedBefore[id]).toBe("split");
    }
  });
});
