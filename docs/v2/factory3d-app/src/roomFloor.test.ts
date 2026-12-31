// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  FLOOR_MAX_EDGE,
  createRoomFloor,
  fitFloorSize,
  fitFloorWorldSize,
  layoutTiles,
} from "./scene/roomFloor.ts";

describe("fitFloorSize", () => {
  it("caps the longest edge and keeps the aspect ratio", () => {
    const fit = fitFloorSize(3000, 2000);
    expect(fit.width).toBe(FLOOR_MAX_EDGE);
    expect(fit.height).toBe(683);
  });

  it("caps portrait sheets by their height", () => {
    const fit = fitFloorSize(2000, 4000);
    expect(fit.height).toBe(FLOOR_MAX_EDGE);
    expect(fit.width).toBe(512);
  });

  it("never upscales a small image", () => {
    expect(fitFloorSize(300, 200)).toEqual({ width: 300, height: 200 });
  });

  it("falls back to a square for unusable sizes", () => {
    expect(fitFloorSize(0, 0)).toEqual({ width: 256, height: 256 });
    expect(fitFloorSize(Number.NaN, 10)).toEqual({ width: 256, height: 256 });
  });

  it("never returns an edge above the limit, whatever the input", () => {
    for (const [w, h] of [
      [5000, 10],
      [10, 5000],
      [1025, 1025],
    ] as const) {
      const fit = fitFloorSize(w, h);
      expect(Math.max(fit.width, fit.height)).toBeLessThanOrEqual(FLOOR_MAX_EDGE);
      expect(Math.min(fit.width, fit.height)).toBeGreaterThanOrEqual(1);
    }
  });
});

describe("fitFloorWorldSize", () => {
  it("fits the aspect inside the world box", () => {
    expect(fitFloorWorldSize(1, 2, 4)).toEqual({ width: 2, depth: 4 });
    expect(fitFloorWorldSize(2, 1, 4)).toEqual({ width: 4, depth: 2 });
  });
});

describe("layoutTiles", () => {
  it("places every field on a distinct tile inside the floor", () => {
    const grid = layoutTiles(10, 4, 4);
    const seen = new Set<string>();
    for (let i = 0; i < 10; i += 1) {
      const { x, z } = grid.center(i);
      expect(Math.abs(x)).toBeLessThanOrEqual(2);
      expect(Math.abs(z)).toBeLessThanOrEqual(2);
      seen.add(`${x.toFixed(4)},${z.toFixed(4)}`);
    }
    expect(seen.size).toBe(10);
    expect(grid.cols * grid.rows).toBeGreaterThanOrEqual(10);
  });

  it("walks fields in reading order, row by row", () => {
    const grid = layoutTiles(6, 3, 2);
    const a = grid.center(0);
    const b = grid.center(1);
    expect(b.x).toBeGreaterThan(a.x);
    expect(b.z).toBe(a.z);
    const next = grid.center(grid.cols);
    expect(next.z).toBeGreaterThan(a.z);
  });

  it("copes with no fields", () => {
    const grid = layoutTiles(0, 4, 4);
    expect(grid.center(0)).toEqual({ x: 0, z: 0 });
  });
});

describe("floor textures", () => {
  it("replaces the textures when the sheet image changes size", () => {
    const makeCanvas = (width: number, height: number) =>
      ({
        width,
        height,
        getContext: () => {
          const noop = () => undefined;
          return { drawImage: noop, fillRect: noop, clearRect: noop };
        },
      }) as never;
    const floor = createRoomFloor(makeCanvas);
    const material = (floor.group.children[0] as THREE.Mesh)
      .material as THREE.MeshBasicMaterial;
    const before = material.map;
    floor.setSheetImage({ width: 160, height: 139 } as never);
    expect(material.map).not.toBe(before);
    floor.dispose();
  });
});
