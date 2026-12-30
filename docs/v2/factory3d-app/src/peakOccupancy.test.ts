// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { innerSlotForKind } from "./domain/innerSlots.ts";
import { peakOccupancySeq } from "./domain/peakOccupancy.ts";
import type { FactoryEvent } from "./types/index.ts";

const located = (seq: number, sheet: string, bay: string) => ({
  seq,
  kind: "omr.file.process.located",
  sheet_id: sheet,
  attrs: { bay },
});
const options = {
  locatedBay: (event: FactoryEvent) => event.attrs?.bay ?? null,
  bayForKind: () => null,
  fallbackSeq: 99,
};

describe("peakOccupancySeq", () => {
  it("returns the earliest seq where the bay held the most sheets", () => {
    const events = [
      located(1, "a", "split"),
      located(2, "b", "split"),
      located(3, "a", "evaluate"),
      located(4, "b", "evaluate"),
    ];
    expect(peakOccupancySeq(events, "split", options)).toEqual({ seq: 2, count: 2 });
  });

  it("keeps the fallback seq when the bay never holds a sheet", () => {
    const result = peakOccupancySeq([located(1, "a", "split")], "evaluate", options);
    expect(result).toEqual({ seq: 1, count: 0 });
  });
});

describe("innerSlotForKind", () => {
  const tint = () => 0x123456;
  it("places located markers by bay, never at the origin", () => {
    expect(
      innerSlotForKind("omr.file.process.located", { bay: "ingress" }, tint).x,
    ).toBe(-3.2);
  });
  it("maps detection and evaluation kinds to distinct slots", () => {
    const detect = innerSlotForKind("omr.file.detection.x", {}, tint);
    const evaluate = innerSlotForKind("omr.file.evaluation.y", {}, tint);
    expect(detect.x).not.toBe(evaluate.x);
  });
});
