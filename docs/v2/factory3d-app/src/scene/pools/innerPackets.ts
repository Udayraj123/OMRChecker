/** Child-span blocks of a drilled level, and the field "rain" chips. */
import * as THREE from "three";
import { shortKind } from "../../domain/spanIndex.ts";
import { innerSlotForKind, type InnerSlot } from "../../domain/innerSlots.ts";
import type { PacketMesh } from "../syncL0Meshes.ts";
import type { SpanNode } from "../../types/index.ts";
import type { EntityStore } from "./entityStore.ts";
import { tickDurationRainChips } from "../../domain/playbackSeek.ts";
import { labelSprite } from "../plantMeshes.ts";
import { durationToIntensity } from "../../domain/plantTiming.ts";
import { colorForId } from "./plantLooks.ts";

const MAX_BLOCKS = 48;
const MAX_CHIPS = 48;

export function createInnerPackets({
  innerGroup,
  entities,
}: {
  innerGroup: THREE.Group;
  entities: EntityStore;
}) {
  const chips: PacketMesh[] = [];
  const durationOf = (node: SpanNode) => Number(node.duration_s) || 0;

  function spawnRain(slot: InnerSlot, node: SpanNode) {
    if (chips.length > MAX_CHIPS) {
      const old = chips.shift()!;
      old.parent?.remove(old);
      entities.meshes.delete(old.userData.rainId as string);
    }
    const rainId = `rain:${node.span_id}:${chips.length}`;
    const chip = entities.ensure(
      rainId,
      slot.color,
      { x: 0.14, y: 0.08, z: 0.14 },
      innerGroup,
    );
    chip.position.set(
      slot.x,
      1.4 + Math.random() * 0.4,
      slot.z + (Math.random() - 0.5),
    );
    chip.userData.rainId = rainId;
    chip.userData.target = new THREE.Vector3(slot.x, 0.2, slot.z);
    chip.userData.ttl = 1.2 + durationToIntensity(durationOf(node));
    chips.push(chip);
  }

  function addBlock(
    node: SpanNode,
    slot: InnerSlot,
    target: THREE.Vector3,
    light: boolean,
  ) {
    const mesh = entities.ensure(
      node.span_id,
      slot.color,
      node.field_id ? { x: 0.28, y: 0.12, z: 0.28 } : { x: 0.7, y: 0.22, z: 0.7 },
      innerGroup,
    );
    mesh.position.copy(target);
    if (!light && !node.field_id) {
      const tag = labelSprite(shortKind(node.kind).split(".").slice(-2).join("."));
      tag.position.set(target.x, target.y + 0.55, target.z);
      tag.userData.forSpan = node.span_id;
      innerGroup.add(tag);
    }
    if (node.field_id && node.status === "finished") spawnRain(slot, node);
    return mesh;
  }

  function sync(
    nodes: readonly SpanNode[],
    { light = false }: { light?: boolean } = {},
  ) {
    innerGroup.visible = true;
    const capped = nodes.slice(0, MAX_BLOCKS);
    const live = new Set(capped.map((node) => node.span_id));
    for (const [id, mesh] of [...entities.meshes]) {
      if (!live.has(id) && !id.startsWith("rain:")) {
        mesh.parent?.remove(mesh);
        entities.meshes.delete(id);
      }
    }
    // Drop leftover sprites (labels) once when membership changes.
    if (!light) {
      innerGroup.children
        .filter((child) => child instanceof THREE.Sprite)
        .forEach((sprite) => innerGroup.remove(sprite));
    }
    const counts: Record<number, number> = {};
    for (const node of capped) {
      const slot = innerSlotForKind(node.kind, node.attrs || {}, colorForId);
      counts[slot.x] = (counts[slot.x] || 0) + 1;
      const stack = counts[slot.x]! - 1;
      const intensity = durationToIntensity(durationOf(node));
      const target = new THREE.Vector3(
        slot.x,
        0.4 + (node.status === "finished" ? 0 : 0.15) + intensity * 0.08,
        slot.z + (stack % 6) * 0.22 - 0.4,
      );
      const mesh =
        entities.meshes.get(node.span_id) ?? addBlock(node, slot, target, light);
      mesh.userData.target = target;
      mesh.userData.node = node;
      mesh.scale.setScalar(
        (node.status === "started" ? 1.12 : 1) * (1 + intensity * 0.35),
      );
    }
  }

  return {
    sync,
    animate(dt: number) {
      tickDurationRainChips(chips, entities.meshes, dt);
    },
    get busy() {
      return chips.length > 0;
    },
  };
}
