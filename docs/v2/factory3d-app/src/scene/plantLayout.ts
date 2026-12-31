/**
 * The plant topology for the loaded trace: which stations exist and where.
 * Main row = ingress → junctions → split → collector → [evaluate?] → chutes,
 * with the kind bays between split and collector.
 */
import * as THREE from "three";
import { beltStationPlan, stationsToClearOnRebuild } from "./beltLayout.ts";
import type { SceneRegistry } from "./sceneRegistry.ts";
import { buildTopology } from "./topology.ts";
import { PLANT_LAYOUT } from "../domain/plantTheme.ts";

export function createPlantLayout({
  registry,
  onStationsReplaced,
  onTrackEdgesCleared,
}: {
  registry: Pick<SceneRegistry, "commit" | "areaHits">;
  onStationsReplaced: () => void;
  onTrackEdgesCleared: () => void;
}) {
  const positions: Record<string, THREE.Vector3 | undefined> = {};
  const divertHub = new THREE.Vector3(0, 0.08, 0);
  let kindTracks: string[] = [];
  let junctionIds: string[] = [];
  let includesEvaluate = false;
  let generation = 0;

  function rebuild(
    nextJunctionIds: readonly string[],
    {
      includeEvaluate = false,
      kindTracks: wantedTracks = null,
    }: {
      includeEvaluate?: boolean;
      kindTracks?: readonly string[] | null;
    } = {},
  ) {
    const tracks = wantedTracks || kindTracks;
    for (const id of stationsToClearOnRebuild(
      Object.keys(positions),
      includeEvaluate,
    )) {
      Reflect.deleteProperty(positions, id);
    }
    includesEvaluate = includeEvaluate;
    junctionIds = [...nextJunctionIds];
    const plan = beltStationPlan(junctionIds, {
      includeEvaluate,
      kindTracks: tracks,
      layout: PLANT_LAYOUT,
      packetY: PLANT_LAYOUT.packetY,
    });
    kindTracks = [...plan.trackIds];
    for (const { id, x, y, z } of plan.stations) {
      positions[id] = new THREE.Vector3(x, y, z);
    }
    divertHub.set(plan.divertHub.x, plan.divertHub.y, plan.divertHub.z);
    onStationsReplaced();
    onTrackEdgesCleared();
    generation += 1;
    registry.commit({
      topology: buildTopology({ generation, plan, positions, includeEvaluate }),
    });
  }

  return {
    positions,
    divertHub,
    rebuild,
    /** Invisible pad volumes, for picking. */
    get hitMeshes() {
      return [...registry.areaHits.values()];
    },
    get kindTracks() {
      return kindTracks;
    },
    get junctionIds() {
      return junctionIds;
    },
    get includesEvaluate() {
      return includesEvaluate;
    },
  };
}

export type PlantLayout = ReturnType<typeof createPlantLayout>;
