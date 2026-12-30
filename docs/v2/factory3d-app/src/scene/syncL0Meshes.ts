/**
 * L0 packet mesh sync orchestration.
 * Boot owns ensureEntity / sinkApproach / laneForSheet and scene Maps.
 */
import {
  packetCopyStyle,
  packetEmissiveFromConfidence,
  packetLaneOffset,
  packetLaneSlots,
  packetSpawnPoint,
  type SheetConfidence,
} from "../domain/l0Packets.ts";
import type * as THREE from "three";
import type { SheetPlacement } from "../domain/feLatch.ts";
import type { FactoryEvent, RoutedSheetMeta } from "../types/index.ts";
import type { StationPositions } from "./beltLayout.ts";

export type PacketMesh = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;

export interface SyncL0Deps {
  THREE: Pick<typeof THREE, "Color">;
  innerGroup: { visible: boolean };
  entityMeshes: Map<string, PacketMesh>;
  plantStations: StationPositions;
  scene: THREE.Object3D;
  packetColorForRoute: (meta: RoutedSheetMeta | null, nodeId: string) => number;
  ensureEntity: (
    id: string,
    color: number,
    size: { x: number; y: number; z: number },
    parent: THREE.Object3D,
  ) => PacketMesh;
  sheetConfidenceSummary: (
    events: readonly FactoryEvent[],
    sheetId: string,
  ) => SheetConfidence;
  defaultLowConfidenceBelow: () => number;
  laneForSheet: (sheetId: string) => number;
  /** Null only for a station without a position, which is skipped here. */
  sinkApproach: (nodeId: string, lane: number) => THREE.Vector3[] | null;
  laneSlotHost: { _laneSlots?: number };
}

/**
 * Sync L0 sheet packet meshes to placements; prune dead non-rain entities.
 * Mutates `entityMeshes` and mesh.userData. Stores lane slots on `laneSlotHost._laneSlots`.
 */
export function syncL0Meshes(
  placements: readonly SheetPlacement[] | null | undefined,
  routedMeta: Readonly<Record<string, RoutedSheetMeta>> = {},
  eventsUpTo: readonly FactoryEvent[] = [],
  deps: SyncL0Deps,
) {
  const {
    THREE,
    innerGroup,
    entityMeshes,
    plantStations,
    scene,
    packetColorForRoute,
    ensureEntity,
    sheetConfidenceSummary,
    defaultLowConfidenceBelow,
    laneForSheet,
    sinkApproach,
    laneSlotHost,
  } = deps;

  innerGroup.visible = false;
  const live = new Set<string>();
  const offsets: Record<string, number | undefined> = {};
  for (const place of placements || []) {
    const sheetId = place.sheetId;
    const nodeId = place.nodeId;
    const meshId = place.meshId || sheetId;
    const isCopy = Boolean(place.isCopy);
    live.add(meshId);
    if (!plantStations[nodeId]) continue;
    offsets[nodeId] = (offsets[nodeId] || 0) + 1;
    const existed = entityMeshes.has(meshId);
    const routeMeta = routedMeta[sheetId] || null;
    const packetColor = packetColorForRoute(routeMeta, nodeId);
    const mesh = ensureEntity(
      meshId,
      packetColor,
      { x: 0.72, y: 0.14, z: 0.95 },
      scene,
    );
    if (mesh.material?.color) mesh.material.color.setHex(packetColor);
    // Soft glow from sheet_confidence once threshold_calculation has run.
    if (mesh.material) {
      const conf = sheetConfidenceSummary(eventsUpTo, sheetId);
      const emissive = packetEmissiveFromConfidence(conf, defaultLowConfidenceBelow());
      mesh.material.emissive = new THREE.Color(emissive.color);
      mesh.material.emissiveIntensity = emissive.intensity;
      // Track copies read as siblings of the same sheet (slightly ghosted).
      const copy = packetCopyStyle(isCopy);
      mesh.material.transparent = copy.transparent;
      mesh.material.opacity = copy.opacity;
    }
    mesh.scale.setScalar(packetCopyStyle(isCopy).scale);
    mesh.userData.routeReason = routeMeta?.route_reason || null;
    mesh.userData.diagnosisCode = routeMeta?.diagnosis_code || null;
    mesh.userData.isCopy = isCopy;
    const stagger = laneForSheet(sheetId);
    // Spread across worker-lane slots (not hard-coded 3) so ×10 batches
    // do not stack into three visually identical piles.
    const slots = packetLaneSlots(laneSlotHost._laneSlots);
    const lane = packetLaneOffset(offsets[nodeId], stagger, slots);
    const path = sinkApproach(nodeId, lane)!;
    const previous: unknown = mesh.userData.stationId;
    // New packets spawn on ingress (not world origin) so the first lerp
    // does not fly out of the scene center. Copies spawn from detect.
    if (!existed) {
      const spawnSpec = packetSpawnPoint({
        isCopy,
        split: plantStations.split,
        ingress: plantStations.ingress,
        lane,
        path0: path[0],
      });
      if (spawnSpec) {
        mesh.position.set(spawnSpec.x, spawnSpec.y, spawnSpec.z);
      }
    }
    if (previous !== nodeId) {
      mesh.userData.stationId = nodeId;
      mesh.userData.path = path;
      mesh.userData.pathIndex = 0;
      mesh.userData.target = path[0]!.clone();
    } else if (!mesh.userData.target) {
      mesh.userData.path = path;
      mesh.userData.pathIndex = path.length - 1;
      mesh.userData.target = path[path.length - 1]!.clone();
    }
    mesh.userData.sheetId = sheetId;
    mesh.userData.spanHint = "file";
    mesh.visible = true;
    mesh.renderOrder = 2;
  }
  for (const [id, mesh] of [...entityMeshes.entries()]) {
    if (id.startsWith("rain:")) continue;
    if (!live.has(id)) {
      mesh.parent?.remove(mesh);
      entityMeshes.delete(id);
    }
  }
}
