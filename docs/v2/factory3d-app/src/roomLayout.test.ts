// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  fieldGeometries,
  floorPoint,
  parseSheetFrame,
  towerHeight,
  MAX_TOWER_HEIGHT,
} from "./domain/roomLayout.ts";

const FRAME = { width: 1000, height: 500 };

function item(name: string, x: number, y: number, mean: number, extra = {}) {
  return {
    name,
    bubble: name.slice(-1),
    mean,
    center_x_px: x,
    center_y_px: y,
    bubble_width_px: 40,
    bubble_height_px: 20,
    ...extra,
  };
}

describe("parseSheetFrame", () => {
  it("accepts a positive [width, height] pair", () => {
    expect(parseSheetFrame([1189, 1682])).toEqual({ width: 1189, height: 1682 });
  });

  it.each([null, undefined, [0, 10], [10], "x", [10, -1], [NaN, 4]])(
    "rejects %j",
    (raw) => {
      expect(parseSheetFrame(raw)).toBeNull();
    },
  );
});

describe("towerHeight", () => {
  it("is proportional to the mean and capped at the maximum", () => {
    expect(towerHeight(255)).toBeCloseTo(MAX_TOWER_HEIGHT);
    expect(towerHeight(127.5)).toBeCloseTo(MAX_TOWER_HEIGHT / 2);
    expect(towerHeight(0)).toBe(0);
    expect(towerHeight(400)).toBeCloseTo(MAX_TOWER_HEIGHT);
    expect(towerHeight(-5)).toBe(0);
  });
});

describe("floorPoint", () => {
  it("maps sheet fractions onto a floor centred on the origin", () => {
    const floor = { width: 4, depth: 2 };
    expect(floorPoint({ u: 0, v: 0 }, floor)).toEqual({ x: -2, z: -1 });
    expect(floorPoint({ u: 1, v: 1 }, floor)).toEqual({ x: 2, z: 1 });
    expect(floorPoint({ u: 0.5, v: 0.5 }, floor)).toEqual({ x: 0, z: 0 });
  });
});

describe("fieldGeometries", () => {
  const entries = [
    {
      fieldId: "q1",
      detectAttrs: {
        bubble_items: [item("q1_A", 100, 50, 200), item("q1_B", 200, 50, 60)],
      },
      interpretAttrs: {
        bubble_items: [
          { mark_state: "unmarked", in_confusion_zone: false },
          { mark_state: "marked", in_confusion_zone: true },
        ],
      },
    },
    { fieldId: "no-geometry", detectAttrs: { bubble_items: [{ mean: 90 }] } },
  ];

  it("places each bubble as a fraction of the sheet frame", () => {
    const [first] = fieldGeometries(entries, FRAME);
    expect(first?.bubbles.map((b) => [b.u, b.v])).toEqual([
      [0.1, 0.1],
      [0.2, 0.1],
    ]);
    expect(first?.bubbles[0]?.width).toBeCloseTo(0.04);
    expect(first?.bubbles[0]?.height).toBeCloseTo(0.04);
  });

  it("carries mark state, confusion and the answer letter", () => {
    const [first] = fieldGeometries(entries, FRAME);
    expect(first?.bubbles.map((b) => [b.value, b.marked, b.confused])).toEqual([
      ["A", false, false],
      ["B", true, true],
    ]);
  });

  it("bounds the field by its bubbles and centres on that box", () => {
    const [first] = fieldGeometries(entries, FRAME);
    const bounds = first?.bounds;
    expect(bounds?.uMin).toBeCloseTo(0.08);
    expect(bounds?.uMax).toBeCloseTo(0.22);
    expect(bounds?.vMin).toBeCloseTo(0.08);
    expect(bounds?.vMax).toBeCloseTo(0.12);
    expect(first?.center.u).toBeCloseTo(0.15);
    expect(first?.center.v).toBeCloseTo(0.1);
  });

  it("is null for a field without positions, and for every field without a frame", () => {
    expect(fieldGeometries(entries, FRAME)[1]).toBeNull();
    expect(fieldGeometries(entries, null)).toEqual([null, null]);
  });

  it("treats bubbles as unmarked before interpretation arrives", () => {
    const [first] = fieldGeometries(
      [{ fieldId: "q1", detectAttrs: entries[0]?.detectAttrs }],
      FRAME,
    );
    expect(first?.bubbles.every((b) => !b.marked && !b.confused)).toBe(true);
  });
});
