/** Sheet packets riding the belt at the plant root. */
import type { EntityStore } from "./entityStore.ts";
import type { PlantLayout } from "../plantLayout.ts";
import * as THREE from "three";
import { sheetConfidenceSummary } from "../../paint/detectBayPaint.ts";
import { packetColorForRoute } from "../../domain/routeEncoding.ts";
import { PLANT_LAYOUT } from "../../domain/plantTheme.ts";
import { hash } from "../../domain/sheetLanes.ts";
import { syncL0Meshes } from "../syncL0Meshes.ts";
import type { SheetPlacement } from "../../domain/feLatch.ts";
import type { FactoryEvent, RoutedSheetMeta } from "../../types/index.ts";

const CHUTES = new Set(["Results", "MultiMarked", "Errors"]);

const laneForSheet = (sheetId: string) => (hash(sheetId) % 5) - 2;

export interface RootPacketDeps {
  scene: THREE.Object3D;
  innerGroup: THREE.Group;
  entities: EntityStore;
  layout: Pick<PlantLayout, "positions" | "divertHub">;
  lowConfidenceBelow: () => number;
}

export function createRootPackets({
  scene,
  innerGroup,
  entities,
  layout,
  lowConfidenceBelow,
}: RootPacketDeps) {
  const laneSlotHost = { _laneSlots: 3 };
  const packetY = PLANT_LAYOUT.packetY;

  /** Waypoints into a station; chutes are reached through the divert hub. */
  function sinkApproach(nodeId: string, lane: number) {
    const sink = layout.positions[nodeId];
    if (!sink) return null;
    if (CHUTES.has(nodeId)) {
      const hub = layout.divertHub;
      const mid = new THREE.Vector3(
        hub.x + (sink.x - hub.x) * 0.45,
        packetY,
        sink.z * 0.35,
      );
      return [
        hub.clone().setY(packetY),
        mid,
        sink.clone().add(new THREE.Vector3(0, 0.15, lane * 0.25)),
      ];
    }
    // Sit on top of the block, not inside the mesh volume.
    return [sink.clone().add(new THREE.Vector3(0, 0, lane * 0.42))];
  }

  return {
    sync(
      placements: readonly SheetPlacement[],
      routedMeta: Readonly<Record<string, RoutedSheetMeta>>,
      eventsUpTo: readonly FactoryEvent[],
      { laneSlots }: { laneSlots: number },
    ) {
      laneSlotHost._laneSlots = laneSlots;
      syncL0Meshes(placements, routedMeta, eventsUpTo, {
        THREE,
        innerGroup,
        entityMeshes: entities.meshes,
        plantStations: layout.positions,
        scene,
        packetColorForRoute,
        ensureEntity: entities.ensure,
        sheetConfidenceSummary,
        defaultLowConfidenceBelow: lowConfidenceBelow,
        laneForSheet,
        sinkApproach,
        laneSlotHost,
      });
    },
  };
}
