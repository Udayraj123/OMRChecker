// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";

import { bayLocation, PLANT_LOCATION, type Location } from "./domain/location.ts";
import { wirePicking, type PickCanvas, type PickEvent } from "./scene/picking.ts";

type Listener = (event: PickEvent) => void;

function fakeCanvas() {
  const listeners = new Map<string, Listener>();
  const canvas: PickCanvas = {
    addEventListener(type, listener, { signal }) {
      listeners.set(type, listener);
      signal?.addEventListener("abort", () => listeners.delete(type));
    },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
  };
  const fire = (type: string, x = 50, y = 50) => {
    const event = {
      clientX: x,
      clientY: y,
      buttons: 0,
      preventDefault: () => undefined,
    };
    listeners.get(type)?.(event);
  };
  return { canvas, fire };
}

/** One station in the middle of the view. */
function setup(userData: Record<string, unknown>, where: Location = PLANT_LOCATION) {
  const { canvas, fire } = fakeCanvas();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
  camera.position.set(0, 0, 5);
  camera.updateMatrixWorld();
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(),
    new THREE.MeshStandardMaterial(),
  );
  Object.assign(mesh.userData, userData);
  mesh.updateMatrixWorld();
  const onOpenBay = vi.fn();
  const onOpenSpan = vi.fn();
  const onHover = vi.fn();
  const picking = wirePicking({
    stage: { canvas, camera },
    cursor: () => 1,
    location: () => where,
    layout: { kindTracks: [], includesEvaluate: false, hitMeshes: [] },
    walls: { panels: new Map() },
    stations: { meshes: new Map([["split", mesh]]) },
    entities: { meshes: new Map() },
    queries: {
      fileSpanForSheet: () => null,
      firstSpanOfKind: () => null,
      findKindUnder: () => null,
      projectL0: () => ({ locations: {} }),
    },
    onOpenBay,
    onOpenSpan,
    onHover,
  });
  return { fire, mesh, picking, onOpenBay, onOpenSpan, onHover };
}

const station = { kind: "station", stationId: "split" };

describe("canvas picking", () => {
  it("opens the double-clicked bay at the root", () => {
    const { fire, onOpenBay } = setup(station);
    fire("dblclick");
    expect(onOpenBay).toHaveBeenCalledWith("split");
  });

  it("does nothing for a double-click on empty space", () => {
    const { fire, onOpenBay, onOpenSpan } = setup(station);
    fire("dblclick", 1, 1);
    expect(onOpenBay).not.toHaveBeenCalled();
    expect(onOpenSpan).not.toHaveBeenCalled();
  });

  it("drills from a sheet packet inside a bay room", () => {
    const node = { span_id: "n" };
    const { fire, onOpenSpan } = setup({ kind: "entity", node }, bayLocation("split"));
    fire("dblclick");
    expect(onOpenSpan).toHaveBeenCalledWith(node);
  });

  it("lights the hovered mesh until the pointer leaves", () => {
    const { fire, mesh, onHover } = setup(station);
    const rest = mesh.material.emissive.getHex();
    fire("pointermove");
    expect(onHover).toHaveBeenLastCalledWith(true);
    expect(mesh.material.emissive.getHex()).not.toBe(rest);
    fire("pointerleave");
    expect(onHover).toHaveBeenLastCalledWith(false);
    expect(mesh.material.emissive.getHex()).toBe(rest);
  });

  it("stops listening once disposed", () => {
    const { fire, picking, onOpenBay } = setup(station);
    picking.dispose();
    fire("dblclick");
    expect(onOpenBay).not.toHaveBeenCalled();
  });
});
