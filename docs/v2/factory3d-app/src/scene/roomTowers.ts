// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * Bubble towers on the collector-room floor: one box per bubble standing on the
 * bubble's spot, as tall as its mean grey level. A field's towers rise when the
 * character reaches it; slicing the field once it is left behind removes the
 * unmarked towers (above the threshold) and leaves the marked ones standing.
 */
import * as THREE from "three";
import { type FieldGeometry, floorPoint, towerHeight } from "../domain/roomLayout.ts";

const RISE_PER_SECOND = 4;
const MIN_FOOTPRINT = 0.04;
const MAX_FOOTPRINT = 0.18;
const FOOTPRINT_SHARE = 0.8;
const MIN_RENDERED_HEIGHT = 0.0005;

const COLOR_CONFUSED = 0xfacc15;
const COLOR_MARKED = 0x22c55e;
const COLOR_UNMARKED = 0x94a3b8;

interface Tower {
  fieldIndex: number;
  bubbleIndex: number;
  x: number;
  z: number;
  footprintX: number;
  footprintZ: number;
  fullHeight: number;
  marked: boolean;
  /** Current rise, 0 (flat) to 1 (full height). */
  grown: number;
}

function clampFootprint(value: number): number {
  return Math.min(MAX_FOOTPRINT, Math.max(MIN_FOOTPRINT, value));
}

export function createRoomTowers() {
  const group = new THREE.Group();
  group.name = "room-towers";
  const geometry = new THREE.BoxGeometry(1, 1, 1);
  const material = new THREE.MeshStandardMaterial({ color: 0xffffff });
  let mesh: THREE.InstancedMesh | null = null;
  let towers: Tower[] = [];
  /** Sliced fields, with the seconds their unmarked towers still stand. */
  const slicedFields = new Map<number, number>();
  const matrix = new THREE.Matrix4();
  const scratchPosition = new THREE.Vector3();
  const scratchScale = new THREE.Vector3();
  const identity = new THREE.Quaternion();

  function releaseMesh(): void {
    if (!mesh) return;
    group.remove(mesh);
    mesh.dispose();
    mesh = null;
  }

  function targetFraction(tower: Tower, current: number): number {
    if (tower.fieldIndex > current) return 0;
    const holdLeft = slicedFields.get(tower.fieldIndex);
    return !tower.marked && holdLeft !== undefined && holdLeft <= 0 ? 0 : 1;
  }

  function renderedHeight(tower: Tower): number {
    return tower.fullHeight * tower.grown;
  }

  function writeInstance(index: number): void {
    const tower = towers[index];
    if (!mesh || !tower) return;
    const height = Math.max(renderedHeight(tower), MIN_RENDERED_HEIGHT);
    scratchPosition.set(tower.x, height / 2, tower.z);
    scratchScale.set(tower.footprintX, height, tower.footprintZ);
    matrix.compose(scratchPosition, identity, scratchScale);
    mesh.setMatrixAt(index, matrix);
  }

  function setLayout(
    geometries: readonly (FieldGeometry | null)[],
    floor: { width: number; depth: number },
  ): void {
    releaseMesh();
    slicedFields.clear();
    towers = [];
    geometries.forEach((field, fieldIndex) => {
      field?.bubbles.forEach((bubble, bubbleIndex) => {
        const spot = floorPoint(bubble, floor);
        towers.push({
          fieldIndex,
          bubbleIndex,
          x: spot.x,
          z: spot.z,
          footprintX: clampFootprint(bubble.width * floor.width * FOOTPRINT_SHARE),
          footprintZ: clampFootprint(bubble.height * floor.depth * FOOTPRINT_SHARE),
          fullHeight: towerHeight(bubble.mean),
          marked: bubble.marked,
          grown: 0,
        });
      });
    });
    if (!towers.length) return;
    mesh = new THREE.InstancedMesh(geometry, material, towers.length);
    mesh.name = "room-towers-instances";
    mesh.frustumCulled = false;
    const color = new THREE.Color();
    let index = 0;
    for (const field of geometries) {
      for (const bubble of field?.bubbles ?? []) {
        mesh.setColorAt(
          index,
          color.setHex(
            bubble.confused
              ? COLOR_CONFUSED
              : bubble.marked
                ? COLOR_MARKED
                : COLOR_UNMARKED,
          ),
        );
        writeInstance(index);
        index += 1;
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    group.add(mesh);
  }

  function update(deltaSeconds: number, currentField: number): void {
    if (!mesh) return;
    const step = Math.max(deltaSeconds, 0) * RISE_PER_SECOND;
    let changed = false;
    for (const [field, holdLeft] of slicedFields) {
      slicedFields.set(field, holdLeft - Math.max(deltaSeconds, 0));
    }
    towers.forEach((tower, index) => {
      const target = targetFraction(tower, currentField);
      if (tower.grown === target) return;
      const delta = target - tower.grown;
      tower.grown =
        Math.abs(delta) <= step ? target : tower.grown + Math.sign(delta) * step;
      writeInstance(index);
      changed = true;
    });
    if (changed) mesh.instanceMatrix.needsUpdate = true;
  }

  function slice(fieldIndex: number, holdSeconds = 0): void {
    if (!slicedFields.has(fieldIndex)) slicedFields.set(fieldIndex, holdSeconds);
  }

  /** Undo slicing for fields after `fieldIndex` (the cursor moved back). */
  function unsliceAfter(fieldIndex: number): void {
    for (const sliced of [...slicedFields.keys()]) {
      if (sliced > fieldIndex) slicedFields.delete(sliced);
    }
  }

  function findTower(fieldIndex: number, bubbleIndex: number): Tower | undefined {
    return towers.find(
      (tower) => tower.fieldIndex === fieldIndex && tower.bubbleIndex === bubbleIndex,
    );
  }

  return {
    group,
    setLayout,
    update,
    slice,
    unsliceAfter,
    count: () => towers.length,
    heightOf(fieldIndex: number, bubbleIndex: number): number {
      const tower = findTower(fieldIndex, bubbleIndex);
      return tower ? renderedHeight(tower) : 0;
    },
    /** Top centre of a tower in floor coordinates, or null when it does not exist. */
    tipOf(
      fieldIndex: number,
      bubbleIndex: number,
    ): { x: number; y: number; z: number } | null {
      const tower = findTower(fieldIndex, bubbleIndex);
      return tower ? { x: tower.x, y: renderedHeight(tower), z: tower.z } : null;
    },
    dispose(): void {
      releaseMesh();
      geometry.dispose();
      material.dispose();
    },
  };
}
