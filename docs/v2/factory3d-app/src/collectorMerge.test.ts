// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { collectMergeSummary } from "./paint/collectorMerge.ts";

function field(
  seq: number,
  kind: string,
  fieldId: string,
  attrs: Record<string, unknown> = {},
  sheetId = "a.jpg",
) {
  return {
    seq,
    kind: `omr.file.interpretation.${kind}`,
    status: "finished",
    sheet_id: sheetId,
    field_id: fieldId,
    attrs,
  };
}

// The detect bay hands over to the interpret bay, so only interpret merges.
const TRACKS = ["track.bubbles_detect", "track.bubbles_interpret", "track.ocr"];

describe("collectMergeSummary", () => {
  const events = [
    field(1, "bubbles_threshold", "q1", { confidence: 1, value: "A" }),
    field(2, "bubbles_threshold", "q2", { confidence: 0.5, value: "B" }),
    field(3, "ocr", "roll", { confidence: 0.8, value: "42" }),
    field(4, "bubbles_threshold", "q1", { confidence: 0.1 }, "b.jpg"),
  ];

  it("counts merged fields and averages confidence per kind bay", () => {
    const summary = collectMergeSummary(events, TRACKS, "a.jpg", 10);
    const bubbles = summary.rows.find((row) => row.track === "track.bubbles_interpret");
    expect(bubbles).toMatchObject({ fields: 2, label: "bubbles interpret" });
    expect(bubbles?.meanConfidence).toBeCloseTo(0.75);
    expect(summary.rows.find((row) => row.track === "track.ocr")?.fields).toBe(1);
    expect(summary.totalFields).toBe(3);
  });

  it("leaves out bays that hand over to a follow-up bay", () => {
    const summary = collectMergeSummary(events, TRACKS, "a.jpg", 10);
    expect(summary.rows.map((row) => row.track)).toEqual([
      "track.bubbles_interpret",
      "track.ocr",
    ]);
  });

  it("lists the merged answer strings in arrival order", () => {
    const summary = collectMergeSummary(events, TRACKS, "a.jpg", 10);
    expect(summary.answers).toEqual([
      { fieldId: "q1", text: "A" },
      { fieldId: "q2", text: "B" },
      { fieldId: "roll", text: "42" },
    ]);
  });

  it("only sees events up to the cursor and for one sheet", () => {
    expect(collectMergeSummary(events, TRACKS, "a.jpg", 2).totalFields).toBe(2);
    expect(collectMergeSummary(events, TRACKS, "b.jpg", 10).totalFields).toBe(1);
  });

  it("skips started events and non-field points", () => {
    const noise = [
      { ...field(1, "bubbles_threshold", "q1"), status: "started" },
      { ...field(2, "bubbles_threshold", ""), field_id: "" },
    ];
    expect(collectMergeSummary(noise, TRACKS, "a.jpg", 10).totalFields).toBe(0);
  });

  it("reports unknown confidence as null", () => {
    const summary = collectMergeSummary(
      [field(1, "ocr", "roll", { value: "7" })],
      TRACKS,
      "a.jpg",
      10,
    );
    expect(
      summary.rows.find((row) => row.track === "track.ocr")?.meanConfidence,
    ).toBeNull();
  });
});
