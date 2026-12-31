// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * The collector-room character: a small state machine that walks to a field
 * tile and then acts out the field's pace, plus a primitive-shaped stand-in
 * for the model. A loaded glTF can replace the stand-in by returning the same
 * `CharacterRig`.
 */
import * as THREE from "three";
import type { FieldPace } from "../domain/interpretChoreography.ts";

type CharacterAction = "idle" | "walk" | "think" | "slice";

export interface CharacterState {
  x: number;
  z: number;
  /** Radians around the vertical axis; 0 faces +z. */
  heading: number;
  action: CharacterAction;
}

interface Spot {
  x: number;
  z: number;
}

/** Slowest walk, in world units per second. */
export const WALK_SPEED = 6;
/** Longer hops speed up to arrive in about this long, to keep pace with Play. */
const CATCH_UP_S = 0.03;
const MAX_FRAME_S = 0.25;
/** Stand-in size so the character reads next to the bubble towers. */
const CHARACTER_SCALE = 1.3;
const ARRIVED_WITHIN = 1e-4;

const ACTION_AT_REST: Readonly<Record<FieldPace, CharacterAction>> = {
  think: "think",
  quick: "slice",
  normal: "idle",
};

export function createCharacterMachine() {
  const state: CharacterState = { x: 0, z: 0, heading: 0, action: "idle" };
  let target: Spot = { x: 0, z: 0 };
  let restAction: CharacterAction = "idle";

  function focus(spot: Spot, pace: FieldPace): void {
    target = { x: spot.x, z: spot.z };
    restAction = ACTION_AT_REST[pace];
  }

  function place(spot: Spot, pace: FieldPace): void {
    focus(spot, pace);
    state.x = spot.x;
    state.z = spot.z;
    state.action = restAction;
  }

  function tick(deltaSeconds: number): CharacterState {
    const frame = Math.min(Math.max(deltaSeconds, 0), MAX_FRAME_S);
    const dx = target.x - state.x;
    const dz = target.z - state.z;
    const distance = Math.hypot(dx, dz);
    if (distance <= ARRIVED_WITHIN) {
      state.x = target.x;
      state.z = target.z;
      state.action = restAction;
      return { ...state };
    }
    const speed = Math.max(WALK_SPEED, distance / CATCH_UP_S);
    const travel = Math.min(distance, speed * frame);
    state.x += (dx / distance) * travel;
    state.z += (dz / distance) * travel;
    state.heading = Math.atan2(dx, dz);
    state.action = travel >= distance ? restAction : "walk";
    return { ...state };
  }

  return { focus, place, tick, state: () => ({ ...state }) };
}

export interface CharacterRig {
  object: THREE.Object3D;
  apply(state: CharacterState, seconds: number): void;
  dispose(): void;
}

export function createPlaceholderCharacter(): CharacterRig {
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];
  function mesh(
    geometry: THREE.BufferGeometry,
    color: number,
    name: string,
  ): THREE.Mesh {
    const material = new THREE.MeshStandardMaterial({ color });
    geometries.push(geometry);
    materials.push(material);
    const part = new THREE.Mesh(geometry, material);
    part.name = name;
    return part;
  }

  const root = new THREE.Group();
  root.name = "room-character";
  root.scale.setScalar(CHARACTER_SCALE);
  const body = mesh(new THREE.CylinderGeometry(0.1, 0.13, 0.34, 12), 0x2563eb, "body");
  body.position.y = 0.17;
  const head = mesh(new THREE.SphereGeometry(0.1, 12, 10), 0xfcd9b6, "head");
  head.position.y = 0.44;
  const thought = mesh(new THREE.SphereGeometry(0.07, 10, 8), 0xfacc15, "thought");
  thought.position.set(0.08, 0.7, 0);
  const blade = mesh(new THREE.BoxGeometry(0.03, 0.03, 0.36), 0xe5e7eb, "blade");
  blade.position.set(0.17, 0.3, 0.12);
  root.add(body, head, thought, blade);

  function apply(state: CharacterState, seconds: number): void {
    root.position.set(state.x, 0, state.z);
    root.rotation.y = state.heading;
    thought.visible = state.action === "think";
    blade.visible = state.action === "slice";
    root.position.y =
      state.action === "walk" ? Math.abs(Math.sin(seconds * 12)) * 0.03 : 0;
    thought.position.y = 0.7 + Math.sin(seconds * 4) * 0.03;
    blade.rotation.x = state.action === "slice" ? Math.sin(seconds * 18) * 0.9 : 0;
  }

  function dispose(): void {
    for (const geometry of geometries) geometry.dispose();
    for (const material of materials) material.dispose();
  }

  return { object: root, apply, dispose };
}
