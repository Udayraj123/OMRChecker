// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Owns the collector-room set: floor, tiles and character. Everything is built
 * on enter and disposed on exit, so leaving the room leaves nothing behind.
 */
import * as THREE from "three";
import type { FieldStepPlan } from "../domain/interpretChoreography.ts";
import {
  createCharacterMachine,
  createPlaceholderCharacter,
  type CharacterRig,
  type CharacterState,
} from "./roomCharacter.ts";
import { createRoomFloor, type CanvasLike, type RoomFloor } from "./roomFloor.ts";
import type { FieldGeometry } from "../domain/roomLayout.ts";
import { createRoomTowers } from "./roomTowers.ts";

/** Seconds a sliced field keeps its unmarked towers standing. */
const CUT_HOLD_SECONDS = 0.5;

/** An answer letter leaving the tip of a sliced tower, in world coordinates. */
export interface LetterLaunch {
  text: string;
  fieldId: string;
  /** How sure detection was of the field, 0 to 1. */
  confidence: number | null;
  from: { x: number; y: number; z: number };
}

interface Set3d {
  root: THREE.Group;
  floor: RoomFloor;
  rig: CharacterRig;
  machine: ReturnType<typeof createCharacterMachine>;
  towers: ReturnType<typeof createRoomTowers>;
  plans: readonly FieldStepPlan[] | null;
  geometries: readonly (FieldGeometry | null)[];
  index: number;
  /** Highest field index whose slice has already happened. */
  slicedThrough: number;
  launches: LetterLaunch[];
}

export function createRoomStage(
  parent: THREE.Object3D,
  makeCanvas: (width: number, height: number) => CanvasLike,
) {
  let set: Set3d | null = null;

  function enter(origin: { x: number; z: number }): void {
    if (set) exit();
    const root = new THREE.Group();
    root.name = "collector-room-set";
    root.position.set(origin.x, 0, origin.z);
    const floor = createRoomFloor(makeCanvas);
    const rig = createPlaceholderCharacter();
    const towers = createRoomTowers();
    root.add(floor.group, towers.group, rig.object);
    parent.add(root);
    set = {
      root,
      floor,
      rig,
      towers,
      machine: createCharacterMachine(),
      plans: null,
      geometries: [],
      index: -1,
      slicedThrough: -1,
      launches: [],
    };
  }

  function exit(): void {
    if (!set) return;
    parent.remove(set.root);
    set.floor.dispose();
    set.rig.dispose();
    set.towers.dispose();
    set = null;
  }

  /** Rebuilding stands every tower up again, so cut the worked fields once more. */
  function layoutTowers(): void {
    if (!set) return;
    set.towers.setLayout(set.geometries, set.floor.size);
    for (let field = 0; field <= set.slicedThrough; field += 1) {
      set.towers.slice(field);
    }
  }

  /** Follow the room's step index; call whenever plans or the index may differ. */
  function sync(
    plans: readonly FieldStepPlan[],
    index: number,
    geometries: readonly (FieldGeometry | null)[] = [],
  ): void {
    if (!set) return;
    const plansChanged = set.plans !== plans;
    const geometriesChanged = set.geometries !== geometries;
    if (!plansChanged && !geometriesChanged && set.index === index) return;
    const previous = set.index;
    set.plans = plans;
    set.geometries = geometries;
    set.index = index;
    set.floor.setTiles(
      plans.map((entry) => entry.pace),
      index,
      geometries,
    );
    if (geometriesChanged || plansChanged) {
      set.slicedThrough = -1;
      layoutTowers();
    }
    const jumped = previous < 0 || plansChanged || Math.abs(index - previous) > 1;
    if (index < previous) {
      // The field stepped back to is on screen again, so it stands whole.
      set.towers.unsliceAfter(index - 1);
      set.slicedThrough = Math.min(set.slicedThrough, index - 1);
    }
    if (!plansChanged && index === previous + 1 && set.slicedThrough < previous) {
      sliceField(previous);
    }
    skipSlicesBefore(index);
    const target = plans[index];
    if (!target) return;
    const spot = set.floor.standingSpot(index);
    if (jumped) {
      set.machine.place(spot, target.pace);
    } else {
      set.machine.focus(spot, target.pace);
    }
  }

  /** Fields left behind unworked count as sliced, without letters. */
  function skipSlicesBefore(index: number): void {
    if (!set) return;
    for (let field = set.slicedThrough + 1; field < index; field += 1) {
      set.towers.slice(field);
    }
    set.slicedThrough = Math.max(set.slicedThrough, index - 1);
  }

  /** Remove the field's unmarked towers; marked ones stay and release their answers. */
  function sliceField(field: number): void {
    if (!set) return;
    set.slicedThrough = field;
    set.towers.slice(field, CUT_HOLD_SECONDS);
    const geometry = set.geometries[field];
    geometry?.bubbles.forEach((bubble, bubbleIndex) => {
      if (!bubble.marked) return;
      const tip = set?.towers.tipOf(field, bubbleIndex);
      if (!tip || !set) return;
      set.launches.push({
        text: bubble.value,
        fieldId: geometry.fieldId,
        confidence: set.plans?.[field]?.confidence ?? null,
        from: {
          x: set.root.position.x + tip.x,
          y: set.root.position.y + tip.y,
          z: set.root.position.z + tip.z,
        },
      });
    });
  }

  function setSheetImage(
    image: CanvasImageSource & { width: number; height: number },
  ): void {
    if (!set) return;
    set.floor.setSheetImage(image);
    layoutTowers();
    const target = set.plans?.[set.index];
    if (target) set.machine.place(set.floor.standingSpot(set.index), target.pace);
  }

  function tick(deltaSeconds: number, seconds: number): void {
    if (!set) return;
    const state = set.machine.tick(deltaSeconds);
    set.rig.apply(state, seconds);
    set.towers.update(deltaSeconds, set.index);
  }

  /** Hand over (and forget) the answer letters released since the last call. */
  function takeLetterLaunches(): LetterLaunch[] {
    if (!set?.launches.length) return [];
    const launches = set.launches;
    set.launches = [];
    return launches;
  }

  function characterState(): CharacterState {
    return set ? set.machine.state() : createCharacterMachine().state();
  }

  return {
    enter,
    exit,
    sync,
    setSheetImage,
    tick,
    characterState,
    takeLetterLaunches,
    isActive: () => set !== null,
  };
}
