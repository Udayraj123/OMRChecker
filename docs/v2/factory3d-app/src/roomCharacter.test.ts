// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  WALK_SPEED,
  createCharacterMachine,
  createPlaceholderCharacter,
} from "./scene/roomCharacter.ts";

function settle(machine: ReturnType<typeof createCharacterMachine>) {
  let state = machine.tick(0.1);
  for (let i = 0; i < 100 && state.action === "walk"; i += 1) {
    state = machine.tick(0.1);
  }
  return state;
}

describe("character machine", () => {
  it("starts idle at the origin", () => {
    const machine = createCharacterMachine();
    expect(machine.state()).toMatchObject({ x: 0, z: 0, action: "idle" });
  });

  it("walks a short hop at a steady speed", () => {
    const machine = createCharacterMachine();
    machine.focus({ x: 0.15, z: 0 }, "normal");
    const state = machine.tick(0.01);
    expect(state.action).toBe("walk");
    expect(state.x).toBeCloseTo(WALK_SPEED * 0.01);
    expect(state.z).toBe(0);
  });

  it("dashes across a long hop", () => {
    const machine = createCharacterMachine();
    machine.focus({ x: 3, z: 0 }, "normal");
    expect(machine.tick(0.016).x).toBeGreaterThan(5 * WALK_SPEED * 0.016);
  });

  it("never overshoots the target", () => {
    const machine = createCharacterMachine();
    machine.focus({ x: 0.1, z: 0 }, "normal");
    expect(machine.tick(10).x).toBeCloseTo(0.1);
  });

  it("acts out the pace once it has arrived", () => {
    const cases = [
      ["think", "think"],
      ["quick", "slice"],
      ["normal", "idle"],
    ] as const;
    for (const [pace, action] of cases) {
      const machine = createCharacterMachine();
      machine.focus({ x: 1, z: 1 }, pace);
      expect(settle(machine).action).toBe(action);
    }
  });

  it("faces the direction it walks", () => {
    const machine = createCharacterMachine();
    machine.focus({ x: 0, z: 2 }, "normal");
    const walking = machine.tick(0.1);
    expect(walking.heading).toBeCloseTo(0);
    machine.focus({ x: 2, z: walking.z }, "normal");
    expect(machine.tick(0.1).heading).toBeCloseTo(Math.PI / 2);
  });

  it("ignores a negative or huge frame time", () => {
    const machine = createCharacterMachine();
    machine.focus({ x: 5, z: 0 }, "normal");
    expect(machine.tick(-1).x).toBe(0);
    expect(machine.tick(1000).x).toBeLessThanOrEqual(5);
  });

  it("can jump straight to a spot, as when scrubbing", () => {
    const machine = createCharacterMachine();
    machine.place({ x: 2, z: -1 }, "think");
    expect(machine.state()).toMatchObject({ x: 2, z: -1, action: "think" });
  });
});

describe("placeholder character", () => {
  it("shows only the prop that matches the action", () => {
    const character = createPlaceholderCharacter();
    character.apply({ x: 1, z: 2, heading: 0, action: "think" }, 0);
    expect(character.object.position.x).toBe(1);
    expect(character.object.position.z).toBe(2);
    expect(character.object.getObjectByName("thought")?.visible).toBe(true);
    expect(character.object.getObjectByName("blade")?.visible).toBe(false);
    character.apply({ x: 1, z: 2, heading: 0, action: "slice" }, 0);
    expect(character.object.getObjectByName("thought")?.visible).toBe(false);
    expect(character.object.getObjectByName("blade")?.visible).toBe(true);
    character.dispose();
  });
});
