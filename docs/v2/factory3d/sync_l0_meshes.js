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
} from "./l0_packets.js";

/**
 * Sync L0 sheet packet meshes to placements; prune dead non-rain entities.
 * Mutates `entityMeshes` and mesh.userData. Stores lane slots on `laneSlotHost._laneSlots`.
 *
 * @param {unknown[]} placements
 * @param {Record<string, unknown>} routedMeta
 * @param {unknown[]} eventsUpTo
 * @param {{
 *   THREE: { Color: new (hex: number) => unknown },
 *   innerGroup: { visible: boolean },
 *   entityMeshes: Map<string, any>,
 *   plantStations: Record<string, { x: number, y: number, z: number }>,
 *   scene: unknown,
 *   packetColorForRoute: (meta: unknown, nodeId: string) => number,
 *   ensureEntity: (id: string, color: number, size: object, parent: unknown) => any,
 *   sheetConfidenceSummary: (events: unknown[], sheetId: string) => unknown,
 *   defaultLowConfidenceBelow: () => number,
 *   laneForSheet: (sheetId: string) => number,
 *   sinkApproach: (nodeId: string, lane: number) => { clone: () => unknown }[],
 *   laneSlotHost: { _laneSlots?: number },
 * }} deps
 */
export function syncL0Meshes(
  placements,
  routedMeta = {},
  eventsUpTo = [],
  deps,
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
  const live = new Set();
  const offsets = {};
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
    if (mesh.material && mesh.material.color)
      mesh.material.color.setHex(packetColor);
    // Soft glow from sheet_confidence once threshold_calculation has run.
    if (mesh.material) {
      const conf = sheetConfidenceSummary(eventsUpTo, sheetId);
      const emissive = packetEmissiveFromConfidence(
        conf,
        defaultLowConfidenceBelow(),
      );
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
    const path = sinkApproach(nodeId, lane);
    const previous = mesh.userData.stationId;
    // New packets spawn on ingress (not world origin) so the first lerp
    // does not fly out of the scene center. Copies spawn from detect.
    if (!existed) {
      const spawnSpec = packetSpawnPoint({
        isCopy,
        detect: plantStations.detect,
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
      mesh.userData.target = path[0].clone();
    } else if (!mesh.userData.target) {
      mesh.userData.path = path;
      mesh.userData.pathIndex = path.length - 1;
      mesh.userData.target = path[path.length - 1].clone();
    }
    mesh.userData.sheetId = sheetId;
    mesh.userData.spanHint = "file";
    mesh.visible = true;
    mesh.renderOrder = 2;
  }
  for (const [id, mesh] of [...entityMeshes.entries()]) {
    if (id.startsWith("rain:")) continue;
    if (!live.has(id)) {
      mesh.parent && mesh.parent.remove(mesh);
      entityMeshes.delete(id);
    }
  }
}
