/** Sheet packets at the plant root, span blocks once drilled in. */
import type * as THREE from "three";
import { atRoot } from "../../domain/location.ts";
import { entitiesStillMoving, tickEntityLerp } from "../../domain/playbackSeek.ts";
import { workerCount } from "../../domain/traceSlice.ts";
import type { Pool } from "../pool.ts";
import { createEntityStore } from "./entityStore.ts";
import { createInnerPackets } from "./innerPackets.ts";
import { createRootPackets, type RootPacketDeps } from "./rootPackets.ts";

export function createSheetPackets({
  innerGroup,
  ...deps
}: Omit<RootPacketDeps, "entities" | "innerGroup"> & { innerGroup: THREE.Group }) {
  const entities = createEntityStore();
  const root = createRootPackets({ ...deps, innerGroup, entities });
  const inner = createInnerPackets({ innerGroup, entities });

  return {
    meshes: entities.meshes,
    apply({ location, placements, viewState, shownEvents, nodes, light, locations }) {
      if (!atRoot(location)) {
        inner.sync(nodes, { light });
        return;
      }
      root.sync(placements, viewState.routedMeta || {}, shownEvents, {
        laneSlots: workerCount(viewState, Object.keys(locations).length || 3),
      });
    },
    clear() {
      entities.clear();
      innerGroup.clear();
    },
    tick(dt: number) {
      inner.animate(dt);
      for (const mesh of entities.meshes.values()) tickEntityLerp(mesh, dt);
    },
    get busy() {
      return inner.busy || entitiesStillMoving(entities.meshes);
    },
  } satisfies Pool & Record<string, unknown>;
}

export type SheetPackets = ReturnType<typeof createSheetPackets>;
