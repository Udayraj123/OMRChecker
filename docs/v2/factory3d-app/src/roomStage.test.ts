// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { FieldStepPlan } from "./domain/interpretChoreography.ts";
import {
  towerHeight,
  type FieldBubble,
  type FieldGeometry,
} from "./domain/roomLayout.ts";
import { createRoomStage } from "./scene/roomStage.ts";

function fakeCanvas(width: number, height: number) {
  return Object.assign(new EventTarget(), {
    width,
    height,
    getContext: () => null,
  });
}

function plan(fieldId: string, pace: FieldStepPlan["pace"]): FieldStepPlan {
  return {
    fieldId,
    pace,
    confidence: 0.5,
    confusedBubbles: pace === "think" ? ["b0"] : [],
    quickStreak: null,
  };
}

function setup() {
  const parent = new THREE.Group();
  const stage = createRoomStage(parent, fakeCanvas);
  return { parent, stage };
}

describe("room stage lifecycle", () => {
  it("adds nothing until the room is entered", () => {
    const { parent, stage } = setup();
    expect(parent.children).toHaveLength(0);
    expect(stage.isActive()).toBe(false);
  });

  it("mounts floor and character on enter and removes them on exit", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 1, z: 2 });
    expect(stage.isActive()).toBe(true);
    expect(parent.children).toHaveLength(1);
    expect(parent.children[0]!.position.x).toBe(1);
    stage.exit();
    expect(stage.isActive()).toBe(false);
    expect(parent.children).toHaveLength(0);
  });

  it("releases every texture, geometry and material on exit", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const disposed = vi.fn();
    parent.traverse((object) => {
      if (!(object instanceof THREE.Mesh)) return;
      const mesh = object as THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;
      mesh.geometry.addEventListener("dispose", disposed);
      mesh.material.addEventListener("dispose", disposed);
      mesh.material.map?.addEventListener("dispose", disposed);
    });
    stage.exit();
    expect(disposed).toHaveBeenCalled();
  });

  it("starts clean on every entry", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const first = parent.children[0];
    stage.exit();
    stage.enter({ x: 0, z: 0 });
    expect(parent.children[0]).not.toBe(first);
  });

  it("tolerates exit and sync without a room", () => {
    const { stage } = setup();
    expect(() => {
      stage.exit();
    }).not.toThrow();
    expect(() => {
      stage.sync([plan("q", "normal")], 0);
    }).not.toThrow();
    expect(() => {
      stage.tick(0.016, 1);
    }).not.toThrow();
  });
});

describe("room stage following the step index", () => {
  it("walks the character to the focused tile", () => {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const plans = [plan("q1", "normal"), plan("q2", "normal"), plan("q3", "normal")];
    stage.sync(plans, 0);
    const start = stage.characterState();
    stage.sync(plans, 1);
    stage.tick(0.02, 0.02);
    const moved = stage.characterState();
    expect(Math.hypot(moved.x - start.x, moved.z - start.z)).toBeGreaterThan(0);
    expect(moved.action).toBe("walk");
  });

  it("keeps up with confident fields across the whole floor", () => {
    const { stage } = setup();
    const plans = [plan("q1", "quick"), plan("q2", "quick"), plan("q3", "quick")];
    const geometries = [0.05, 0.95, 0.1].map((u, i) =>
      geometry(`q${i + 1}`, u, [true]),
    );
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 0, geometries);
    for (const index of [1, 2]) {
      stage.sync(plans, index, geometries);
      for (let i = 0; i < 10; i += 1) stage.tick(0.016, i * 0.016);
      const followed = stage.characterState();
      const { stage: placed } = setup();
      placed.enter({ x: 0, z: 0 });
      placed.sync(plans, index, geometries);
      placed.tick(0, 0);
      expect(followed.x).toBeCloseTo(placed.characterState().x);
      expect(followed.z).toBeCloseTo(placed.characterState().z);
    }
  });

  it("thinks on arrival at a confusion field", () => {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const plans = [plan("q1", "normal"), plan("q2", "think")];
    stage.sync(plans, 0);
    stage.sync(plans, 1);
    for (let i = 0; i < 40; i += 1) stage.tick(0.1, i * 0.1);
    expect(stage.characterState().action).toBe("think");
  });

  it("jumps instead of walking when the index leaps, as when scrubbing", () => {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const plans = Array.from({ length: 20 }, (_, i) => plan(`q${i}`, "normal"));
    stage.sync(plans, 0);
    stage.sync(plans, 15);
    expect(stage.characterState().action).toBe("idle");
  });

  it("holds position on the trailing sheet-wide page", () => {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const plans = [plan("q1", "normal"), plan("q2", "normal")];
    stage.sync(plans, 1);
    const before = stage.characterState();
    stage.sync(plans, 2);
    stage.tick(0.1, 0.1);
    expect(stage.characterState()).toMatchObject({ x: before.x, z: before.z });
  });
});

function geometry(fieldId: string, u: number, marks: boolean[]): FieldGeometry {
  const bubbles: FieldBubble[] = marks.map((marked, i) => ({
    name: `${fieldId}_${"ABCD"[i]}`,
    value: "ABCD"[i] ?? "?",
    mean: marked ? 40 : 220,
    u: u + i * 0.03,
    v: 0.5,
    width: 0.02,
    height: 0.02,
    marked,
    confused: false,
  }));
  return {
    fieldId,
    bubbles,
    bounds: { uMin: u, uMax: u + 0.1, vMin: 0.49, vMax: 0.51 },
    center: { u: u + 0.045, v: 0.5 },
  };
}

function runFor(stage: ReturnType<typeof setup>["stage"], seconds: number): void {
  for (let t = 0; t < seconds; t += 0.1) stage.tick(0.1, t);
}

describe("room stage field positions", () => {
  it("stands in front of the field's bubbles, not on a grid cell", () => {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    const plans = [plan("q1", "normal")];
    stage.sync(plans, 0, [geometry("q1", 0.8, [false, true])]);
    const state = stage.characterState();
    expect(state.x).toBeGreaterThan(0.8);
    expect(state.z).toBeGreaterThan(0);
  });

  it("builds one tower per bubble", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync([plan("q1", "normal")], 0, [geometry("q1", 0.2, [true, false, false])]);
    const instanced = parent.getObjectByName(
      "room-towers-instances",
    ) as THREE.InstancedMesh;
    expect(instanced.count).toBe(3);
  });
});

describe("room stage letters", () => {
  const plans = Array.from({ length: 6 }, (_, i) => plan(`q${i}`, "quick"));
  const geometries = plans.map((p, i) =>
    geometry(p.fieldId, 0.1 + i * 0.1, [false, true, true]),
  );

  function entered(index: number) {
    const { stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, index, geometries);
    runFor(stage, 3);
    return stage;
  }

  it("releases the marked answers only once the field is left", () => {
    const stage = entered(0);
    expect(stage.takeLetterLaunches()).toEqual([]);
    stage.sync(plans, 1, geometries);
    const launches = stage.takeLetterLaunches();
    expect(launches.map((l) => l.text)).toEqual(["B", "C"]);
    expect(launches).toMatchObject([
      { fieldId: "q0", confidence: 0.5 },
      { fieldId: "q0", confidence: 0.5 },
    ]);
    expect(launches[0]!.from.y).toBeCloseTo(towerHeight(40));
  });

  it("releases each field's letters once", () => {
    const stage = entered(0);
    stage.sync(plans, 1, geometries);
    expect(stage.takeLetterLaunches()).toHaveLength(2);
    runFor(stage, 3);
    expect(stage.takeLetterLaunches()).toEqual([]);
  });

  it("sends no letters for fields skipped by a jump", () => {
    const stage = entered(0);
    stage.sync(plans, 5, geometries);
    runFor(stage, 3);
    expect(stage.takeLetterLaunches()).toEqual([]);
  });

  it("releases a field's letters again after the cursor moves back over it", () => {
    const stage = entered(1);
    stage.sync(plans, 0, geometries);
    runFor(stage, 1);
    stage.sync(plans, 1, geometries);
    expect(stage.takeLetterLaunches().map((l) => l.fieldId)).toEqual(["q0", "q0"]);
  });

  it("has nothing to hand over outside a room", () => {
    const { stage } = setup();
    expect(stage.takeLetterLaunches()).toEqual([]);
  });
});

/** Rendered height of each tower, in layout order. */
function towerHeights(parent: THREE.Group): number[] {
  const mesh = parent.getObjectByName("room-towers-instances") as THREE.InstancedMesh;
  const matrix = new THREE.Matrix4();
  return Array.from({ length: mesh.count }, (_, index) => {
    mesh.getMatrixAt(index, matrix);
    return new THREE.Vector3().setFromMatrixScale(matrix).y;
  });
}

describe("room stage passed fields", () => {
  const plans = [plan("q1", "normal"), plan("q2", "normal")];
  const geometries = [
    geometry("q1", 0.2, [false, true]),
    geometry("q2", 0.5, [false, true]),
  ];

  it("drops the unmarked towers of a field left before it was worked", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 0, geometries);
    stage.tick(0.1, 0);
    stage.sync(plans, 1, geometries);
    runFor(stage, 1);
    const [unmarked, marked] = towerHeights(parent);
    expect(unmarked).toBeLessThan(0.01);
    expect(marked).toBeCloseTo(towerHeight(40));
  });

  it("keeps them gone when the sheet image arrives and rebuilds the towers", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 1, geometries);
    stage.setSheetImage({ width: 160, height: 139 } as never);
    runFor(stage, 1);
    const [unmarked, marked] = towerHeights(parent);
    expect(unmarked).toBeLessThan(0.01);
    expect(marked).toBeCloseTo(towerHeight(40));
  });

  it("keeps every tower of the field on screen, however long it is paused", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 0, geometries);
    runFor(stage, 10);
    const [unmarked, marked] = towerHeights(parent);
    expect(unmarked).toBeCloseTo(towerHeight(220));
    expect(marked).toBeCloseTo(towerHeight(40));
  });

  it("stands the towers up again on stepping back to a field", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 0, geometries);
    runFor(stage, 1);
    stage.sync(plans, 1, geometries);
    runFor(stage, 2);
    stage.sync(plans, 0, geometries);
    runFor(stage, 2);
    expect(towerHeights(parent)[0]).toBeCloseTo(towerHeight(220));
  });

  it("holds a left field's unmarked towers briefly before dropping them", () => {
    const { parent, stage } = setup();
    stage.enter({ x: 0, z: 0 });
    stage.sync(plans, 0, geometries);
    runFor(stage, 1);
    stage.sync(plans, 1, geometries);
    runFor(stage, 0.4);
    expect(towerHeights(parent)[0]).toBeCloseTo(towerHeight(220));
    runFor(stage, 1);
    expect(towerHeights(parent)[0]).toBeLessThan(0.01);
  });
});
