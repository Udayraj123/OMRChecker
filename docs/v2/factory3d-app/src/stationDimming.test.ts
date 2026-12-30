// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import * as THREE from "three";
import { describe, expect, it } from "vitest";

import { projectL0 } from "./domain/projectL0.ts";
import { createStations } from "./scene/pools/stations.ts";
import type { BoxMesh } from "./scene/sceneRegistry.ts";

const block = (): BoxMesh =>
  new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial());

function setup() {
  const meshes = new Map([
    ["Results", block()],
    ["split", block()],
    ["ingress", block()],
  ]);
  const stations = createStations({
    registry: {
      stations: meshes,
      stationLabels: new Map(),
      badges: new Map(),
      beltIntensity: 1,
    },
  });
  const state = projectL0([], 0, { locatedBay: () => null, bayForKind: () => null });
  const paint = (selectedBayId: string | null) => {
    stations.paint(state, { selectedBayId, cursor: 0 });
  };
  const material = (id: string) => meshes.get(id)!.material;
  return { paint, material };
}

describe("station dimming", () => {
  it.each(["Results", "split"])(
    "recompiles %s when it starts or stops dimming",
    (id) => {
      const { paint, material } = setup();
      paint(null);
      expect(material(id).transparent).toBe(false);
      const opaque = material(id).version;

      paint("ingress");
      expect(material(id).transparent).toBe(true);
      expect(material(id).version).toBe(opaque + 1);

      paint("ingress");
      expect(material(id).version).toBe(opaque + 1);

      paint(null);
      expect(material(id).transparent).toBe(false);
      expect(material(id).version).toBe(opaque + 2);
    },
  );
});
