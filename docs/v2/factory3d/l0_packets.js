/**
 * L0 packet placement / material helpers (pure).
 * Boot owns Three meshes and syncL0Meshes lifetime.
 */

/** Worker-lane slot count for packet stagger (3…12). */
export function packetLaneSlots(configured) {
  return Math.max(3, Math.min(12, Number(configured) || 3));
}

/**
 * Lateral lane offset for the n-th packet at a bay.
 * @param {number} offsetIndex 1-based occupancy counter at this bay
 * @param {number} stagger sheet hash stagger (−2…2 typical)
 * @param {number} slots
 */
export function packetLaneOffset(offsetIndex, stagger, slots) {
  const n = packetLaneSlots(slots);
  return ((offsetIndex - 1) % n) - (n - 1) / 2 + Number(stagger || 0) * 0.08;
}

/**
 * Emissive style from sheet_confidence summary.
 * @returns {{ color: number, intensity: number }}
 */
export function packetEmissiveFromConfidence(
  conf,
  defaultLowConfidenceBelow = 0.35,
) {
  if (!conf || conf.sheetConfidence == null) {
    return { color: 0x000000, intensity: 0.04 };
  }
  const low = conf.lowBelow ?? defaultLowConfidenceBelow;
  const weak = conf.sheetConfidence < low;
  return {
    color: weak ? 0xb91c1c : 0x166534,
    intensity: 0.12 + Math.min(0.55, conf.sheetConfidence * 0.5),
  };
}

/** Ghost opacity / scale for parallel track copies. */
export function packetCopyStyle(isCopy) {
  return {
    transparent: Boolean(isCopy),
    opacity: isCopy ? 0.82 : 1,
    scale: isCopy ? 0.88 : 1,
  };
}

/**
 * Bay activity wall billboard pose relative to a station.
 * @returns {{ x: number, y: number, z: number, rotX: number }}
 */
export function bayWallPanelPose(bayId, station) {
  if (!station) return null;
  const lift = bayId === "evaluate" ? 1.85 : 1.65;
  const out = bayId === "evaluate" ? 1.45 : 1.28;
  return {
    x: station.x,
    y: lift,
    z: station.z + out,
    rotX: -0.14,
  };
}

/**
 * Spawn XYZ for a new packet (ingress, or detect for track copies).
 * @returns {{ x: number, y: number, z: number } | null}
 */
export function packetSpawnPoint({ isCopy, detect, ingress, lane, path0 }) {
  const spawnFrom = isCopy && detect ? detect : ingress;
  if (spawnFrom) {
    return {
      x: spawnFrom.x,
      y: spawnFrom.y,
      z: spawnFrom.z + lane * 0.42,
    };
  }
  if (path0) return { x: path0.x, y: path0.y, z: path0.z };
  return null;
}
