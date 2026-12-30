// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import { paintStrategyLayer } from "./paint/detectBayPaint.ts";

type Layer = Parameters<typeof paintStrategyLayer>[1];

/** Every rectangle filled while painting one detection field with this gap. */
function filledRects(confidenceMaxJump: number | undefined) {
  const rects: number[][] = [];
  const context = new Proxy<Record<string, unknown>>(
    {
      fillRect: (...rect: number[]) => rects.push(rect),
      measureText: () => ({ width: 0 }),
    },
    { get: (target, key) => target[String(key)] ?? (() => undefined) },
  );
  const signals = [180, 190, 200].map((value, index) => ({
    value,
    fieldId: "q1",
    label: `q1_${index}`,
    seq: index + 1,
    confidenceMaxJump,
  }));
  const layer = {
    strategyId: "bubbles_detection",
    title: "means",
    color: "#38bdf8",
    normalizeMode: "mean_0_255",
    signals,
    cuts: [],
  } as unknown as Layer;
  paintStrategyLayer(
    context as unknown as CanvasRenderingContext2D,
    layer,
    { left: 0, right: 400, top: 0, bottom: 300 },
    {
      buckets: 8,
      binSize: 1,
      panel: null,
      eventsUpTo: [],
      allEvents: [],
      activeKindTracks: [],
      fieldPlotSlots: 3,
      defaultLowConfidenceBelow: 0.5,
    },
  );
  return rects;
}

describe("detection mean panel", () => {
  it("scales the bars by the means, not by the size of the gap", () => {
    expect(filledRects(10)).toEqual(filledRects(undefined));
  });
});
