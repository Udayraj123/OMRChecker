// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PLANT_LAYOUT } from "./domain/plantTheme.ts";
import {
  ROOM_LETTER_MAX_ACTIVE,
  createRoomLetters,
  roomLetterSprite,
} from "./scene/roomLetters.ts";

function setup(launchCount: number) {
  const scene = new THREE.Scene();
  let pending = Array.from({ length: launchCount }, (_, index) => ({
    text: "A",
    fieldId: `q${index}`,
    from: { x: 1, y: 0.5, z: 2 },
    confidence: null,
  }));
  const letters = createRoomLetters({
    scene,
    layout: {},
    makeSprite: () => new THREE.Sprite(new THREE.SpriteMaterial({ transparent: true })),
    takeLaunches: () => {
      const out = pending;
      pending = [];
      return out;
    },
    getCursor: () => 7,
  });
  return { scene, letters };
}

/** A document whose canvases record the text drawn on them. */
function stubCanvas() {
  const drawn: string[] = [];
  const context = {
    clearRect: () => undefined,
    strokeText: (text: string) => drawn.push(`stroke ${text}`),
    fillText: (text: string) => drawn.push(`fill ${text}`),
  };
  vi.stubGlobal("document", {
    createElement: () => ({ getContext: () => context }),
  });
  return drawn;
}

describe("room letters", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("lifts a letter straight up from its tower tip and fades it out", () => {
    const { scene, letters } = setup(1);
    letters.launch();
    const sprite = scene.children[0] as THREE.Sprite;
    expect(sprite.position.toArray()).toEqual([1, 0.5, 2]);
    letters.tick(0.55);
    expect(sprite.position.y).toBeGreaterThan(0.5);
    expect(sprite.position.x).toBeCloseTo(1);
    expect(sprite.position.z).toBeCloseTo(2);
    letters.tick(4);
    expect(scene.children).toHaveLength(0);
  });

  it("caps how many letters fly at once and clears them", () => {
    const { scene, letters } = setup(ROOM_LETTER_MAX_ACTIVE + 6);
    letters.launch();
    expect(scene.children).toHaveLength(ROOM_LETTER_MAX_ACTIVE);
    letters.clear();
  });

  it("are outlined and half the size of belt labels", () => {
    const drawn = stubCanvas();
    const sprite = roomLetterSprite("B", "q1");
    expect(drawn).toEqual(["stroke B", "fill B"]);
    expect(sprite.scale.y).toBeCloseTo(PLANT_LAYOUT.streams.scaleY / 2);
  });

  it("stay fully visible for over a second and a half, then go", () => {
    const scene = new THREE.Group();
    const pending = [
      { text: "B", fieldId: "q1", from: { x: 0, y: 0, z: 0 }, confidence: null },
    ];
    const letters = createRoomLetters({
      scene,
      layout: PLANT_LAYOUT,
      makeSprite: () => new THREE.Sprite(new THREE.SpriteMaterial()),
      takeLaunches: () => pending.splice(0),
      getCursor: () => 1,
    });
    letters.launch();
    for (let i = 0; i < 16; i += 1) letters.tick(0.1);
    expect(scene.children).toHaveLength(1);
    expect((scene.children[0] as THREE.Sprite).material.opacity).toBeCloseTo(0.95);
    for (let i = 0; i < 30; i += 1) letters.tick(0.1);
    expect(scene.children).toHaveLength(0);
  });

  it("are more opaque the more confident the field, easing between the ends", () => {
    const scene = new THREE.Group();
    const scores = [0.3, 0.5, 0.6, 0.75, 1, null];
    const pending = scores.map((confidence, index) => ({
      text: "B",
      fieldId: `q${index}`,
      from: { x: 0, y: 0, z: 0 },
      confidence,
    }));
    const made: THREE.Sprite[] = [];
    const letters = createRoomLetters({
      scene,
      layout: PLANT_LAYOUT,
      makeSprite: () => {
        const sprite = new THREE.Sprite(new THREE.SpriteMaterial());
        made.push(sprite);
        return sprite;
      },
      takeLaunches: () => pending.splice(0),
      getCursor: () => 1,
    });
    letters.launch();
    letters.tick(0.1);
    const opacities = made.map((sprite) => sprite.material.opacity);
    const [below, floor, low, middle, sure, unknown] = opacities;
    expect([below, floor]).toEqual([0.25, 0.25]);
    expect(low).toBeCloseTo(0.25 + 0.7 * 0.104);
    expect(middle).toBeCloseTo(0.6);
    expect([sure, unknown]).toEqual([0.95, 0.95]);
  });
});
