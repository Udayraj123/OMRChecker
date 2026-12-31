/** Sheet and span meshes by id, shared by the root and drilled-in views. */
import * as THREE from "three";
import { meshMaterial } from "../plantMeshes.ts";
import type { PacketMesh } from "../syncL0Meshes.ts";

export function createEntityStore() {
  const meshes = new Map<string, PacketMesh>();
  return {
    meshes,
    ensure: (
      id: string,
      color: number,
      size: { x: number; y: number; z: number },
      parent: THREE.Object3D,
    ): PacketMesh => {
      if (meshes.has(id)) return meshes.get(id)!;
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(size.x, size.y, size.z),
        meshMaterial(color, { roughness: 0.55, metalness: 0.08 }),
      );
      mesh.userData = { kind: "entity", entityId: id };
      parent.add(mesh);
      meshes.set(id, mesh);
      return mesh;
    },
    clear() {
      for (const mesh of meshes.values()) mesh.parent?.remove(mesh);
      meshes.clear();
    },
  };
}

export type EntityStore = ReturnType<typeof createEntityStore>;
