// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import { wallTimeline, wallTimeAt } from "./domain/wallTimeline.ts";

const at = (seq: number, ms: number) => ({
  seq,
  kind: "omr.file.process",
  ts: new Date(Date.UTC(2026, 0, 1) + ms).toISOString(),
});

describe("wall-clock timeline", () => {
  it("clusters events into one dot per time slot", () => {
    const events = [at(1, 0), at(2, 0), at(3, 1), at(4, 100)];
    const timeline = wallTimeline(events);
    expect(timeline).toMatchObject({ totalMs: 100, slotMs: 1 });
    expect(timeline?.dots).toEqual([
      { startMs: 0, count: 2, lastSeq: 2 },
      { startMs: 1, count: 1, lastSeq: 3 },
      { startMs: 100, count: 1, lastSeq: 4 },
    ]);
  });

  it.each([
    [119, 1],
    [575, 5],
    [1_000, 10],
    [121_807, 2_000],
  ])("widens the slot for a run of %i ms", (totalMs, slotMs) => {
    const timeline = wallTimeline([at(1, 0), at(2, totalMs)]);
    expect(timeline?.slotMs).toBe(slotMs);
  });

  it("orders slots by time even when events arrive out of order", () => {
    const timeline = wallTimeline([at(1, 50), at(2, 0), at(3, 50)]);
    expect(timeline?.dots).toEqual([
      { startMs: 0, count: 1, lastSeq: 2 },
      { startMs: 50, count: 2, lastSeq: 3 },
    ]);
  });

  it("has nothing to draw without timestamps", () => {
    expect(wallTimeline([{ seq: 1, kind: "x" }])).toBeNull();
  });

  it("places the cursor at the latest time reached", () => {
    const events = [at(1, 0), at(2, 40), at(3, 30), at(4, 90)];
    expect(wallTimeAt(events, 0)).toBe(0);
    expect(wallTimeAt(events, 3)).toBe(40);
    expect(wallTimeAt(events, 4)).toBe(90);
  });
});
