// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { flyVelocity, lookAngles, moveAxes, smoothVelocity } from "./scene/freeFly.ts";
import { resolvePlantKeyAction } from "./ui/uiChrome.ts";

const NO_KEYS = { forward: 0, right: 0, up: 0 };

describe("free fly look", () => {
  it("turns right when the mouse moves right and clamps pitch", () => {
    expect(lookAngles(0, 0, 100, 0).yaw).toBeLessThan(0);
    const looked = lookAngles(0, 0, 0, -100000);
    expect(looked.pitch).toBeLessThan(Math.PI / 2);
    expect(looked.pitch).toBeGreaterThan(1.4);
  });
});

describe("free fly movement", () => {
  it("maps WASD and QE keys to axes and cancels opposites", () => {
    expect(moveAxes(new Set(["w", "d"]))).toEqual({ forward: 1, right: 1, up: 0 });
    expect(moveAxes(new Set(["w", "s", "e"]))).toEqual({ forward: 0, right: 0, up: 1 });
    expect(moveAxes(new Set(["x"]))).toEqual(NO_KEYS);
  });

  it("moves up with Space or E and down with C or Q", () => {
    expect(moveAxes(new Set([" "])).up).toBe(1);
    expect(moveAxes(new Set(["e"])).up).toBe(1);
    expect(moveAxes(new Set(["c"])).up).toBe(-1);
    expect(moveAxes(new Set(["q", "c"])).up).toBe(-1);
  });

  it("moves along the view direction and strafes sideways", () => {
    expect(flyVelocity(0, 0, { ...NO_KEYS, forward: 1 }, 4).z).toBeCloseTo(-4);
    expect(flyVelocity(0, 0, { ...NO_KEYS, right: 1 }, 4).x).toBeCloseTo(4);
  });

  it("does not move faster on diagonals and stays put with no keys", () => {
    expect(
      flyVelocity(0.7, 0.2, { forward: 1, right: 1, up: 0 }, 4).length(),
    ).toBeCloseTo(4);
    expect(flyVelocity(0, 0, NO_KEYS, 4).length()).toBe(0);
  });

  it("eases velocity toward its target without overshooting", () => {
    const velocity = new THREE.Vector3();
    const target = new THREE.Vector3(0, 0, -10);
    smoothVelocity(velocity, target, 0.016, 9);
    expect(velocity.z).toBeLessThan(0);
    expect(velocity.z).toBeGreaterThan(-3);
    for (let frame = 0; frame < 120; frame += 1) {
      smoothVelocity(velocity, target, 0.016, 9);
    }
    expect(velocity.z).toBeGreaterThan(-10.0001);
    expect(velocity.z).toBeCloseTo(-10, 1);
  });

  it("reaches the same speed regardless of frame rate", () => {
    const target = new THREE.Vector3(10, 0, 0);
    const slow = smoothVelocity(new THREE.Vector3(), target, 0.1, 9);
    const fast = new THREE.Vector3();
    for (let frame = 0; frame < 10; frame += 1) smoothVelocity(fast, target, 0.01, 9);
    expect(fast.x).toBeCloseTo(slow.x, 5);
  });

  it("toggles fly mode with F", () => {
    expect(resolvePlantKeyAction("f")).toBe("toggleFly");
    expect(resolvePlantKeyAction("F", { helpOpen: true })).toBeNull();
  });
});
