// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  type FieldBubble,
  type FieldGeometry,
  MAX_TOWER_HEIGHT,
  towerHeight,
} from "./domain/roomLayout.ts";
import { createRoomTowers } from "./scene/roomTowers.ts";

const FLOOR = { width: 4, depth: 2 };

function bubble(name: string, u: number, mean: number, marked = false): FieldBubble {
  return {
    name,
    value: name.slice(-1),
    mean,
    u,
    v: 0.5,
    width: 0.02,
    height: 0.04,
    marked,
    confused: false,
  };
}

function field(fieldId: string, bubbles: FieldBubble[]): FieldGeometry {
  return {
    fieldId,
    bubbles,
    bounds: { uMin: 0, uMax: 1, vMin: 0, vMax: 1 },
    center: { u: 0.5, v: 0.5 },
  };
}

const GEOMETRIES = [
  field("q1", [bubble("q1_A", 0.2, 255), bubble("q1_B", 0.3, 51, true)]),
  null,
  field("q2", [bubble("q2_A", 0.6, 128)]),
];

function settle(towers: ReturnType<typeof createRoomTowers>, current: number): void {
  for (let i = 0; i < 40; i += 1) towers.update(0.1, current);
}

describe("createRoomTowers", () => {
  it("raises towers only for fields the character has reached", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    settle(towers, 0);
    expect(towers.heightOf(0, 0)).toBeCloseTo(towerHeight(255));
    expect(towers.heightOf(2, 0)).toBeCloseTo(0, 2);
    settle(towers, 2);
    expect(towers.heightOf(2, 0)).toBeCloseTo(towerHeight(128));
    towers.dispose();
  });

  it("scales height with the bubble mean", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    settle(towers, 2);
    expect(towers.heightOf(0, 0)).toBeCloseTo(MAX_TOWER_HEIGHT);
    expect(towers.heightOf(0, 1)).toBeCloseTo(MAX_TOWER_HEIGHT * 0.2);
    towers.dispose();
  });

  it("grows gradually rather than jumping", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    towers.update(0.05, 0);
    const early = towers.heightOf(0, 0);
    expect(early).toBeGreaterThan(0);
    expect(early).toBeLessThan(towerHeight(255));
    towers.dispose();
  });

  it("removes only unmarked towers once their field is sliced", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    settle(towers, 0);
    towers.slice(0);
    settle(towers, 0);
    expect(towers.heightOf(0, 1)).toBeCloseTo(towerHeight(51));
    expect(towers.heightOf(0, 0)).toBeCloseTo(0);
    towers.dispose();
  });

  it("holds a sliced field at full height, then sinks it", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    towers.slice(0, 0.5);
    for (let i = 0; i < 4; i += 1) towers.update(0.1, 2);
    expect(towers.heightOf(0, 0)).toBeCloseTo(towerHeight(255));
    towers.update(0.1, 2);
    towers.update(0.1, 2);
    expect(towers.heightOf(0, 0)).toBeGreaterThan(0);
    expect(towers.heightOf(0, 0)).toBeLessThan(towerHeight(255));
    settle(towers, 2);
    expect(towers.heightOf(0, 0)).toBeCloseTo(0);
    towers.dispose();
  });

  it("reports the tip of a tower in floor coordinates", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    settle(towers, 0);
    const tip = towers.tipOf(0, 1);
    expect(tip?.x).toBeCloseTo(-0.8);
    expect(tip?.z).toBeCloseTo(0);
    expect(tip?.y).toBeCloseTo(towerHeight(51));
    expect(towers.tipOf(1, 0)).toBeNull();
    towers.dispose();
  });

  it("drops towers when the layout changes and releases GPU resources", () => {
    const towers = createRoomTowers();
    towers.setLayout(GEOMETRIES, FLOOR);
    towers.setLayout([], FLOOR);
    expect(towers.count()).toBe(0);
    expect(() => {
      towers.dispose();
    }).not.toThrow();
  });
});
