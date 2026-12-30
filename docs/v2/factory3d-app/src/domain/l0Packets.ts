/**
 * L0 packet placement / material helpers (pure).
 * Boot owns Three meshes and syncL0Meshes lifetime.
 */

export interface Point3 {
  x: number;
  y: number;
  z: number;
}

export interface PanelPose extends Point3 {
  rotX: number;
}

/** Floor position of a station; its height comes from the panel. */
type StationSpot = Pick<Point3, "x" | "z">;

export interface SheetConfidence {
  sheetConfidence?: number | null;
  lowBelow?: number | null;
}

export interface PacketEmissive {
  color: number;
  intensity: number;
}

/** Worker-lane slot count for packet stagger (3…12). */
export function packetLaneSlots(
  configured: number | string | null | undefined,
): number {
  return Math.max(3, Math.min(12, Number(configured) || 3));
}

/**
 * Lateral lane offset for the n-th packet at a bay.
 * @param offsetIndex 1-based occupancy counter at this bay
 * @param stagger sheet hash stagger (−2…2 typical)
 */
export function packetLaneOffset(
  offsetIndex: number,
  stagger: number,
  slots: number,
): number {
  const n = packetLaneSlots(slots);
  return ((offsetIndex - 1) % n) - (n - 1) / 2 + Number(stagger || 0) * 0.08;
}

/**
 * Emissive style from sheet_confidence summary.
 */
export function packetEmissiveFromConfidence(
  conf: SheetConfidence | null | undefined,
  defaultLowConfidenceBelow = 0.35,
): PacketEmissive {
  if (conf?.sheetConfidence == null) {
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
export function packetCopyStyle(isCopy: boolean | undefined): {
  transparent: boolean;
  opacity: number;
  scale: number;
} {
  return {
    transparent: Boolean(isCopy),
    opacity: isCopy ? 0.82 : 1,
    scale: isCopy ? 0.88 : 1,
  };
}

/**
 * Bay activity wall billboard pose relative to a station.
 */
export function bayWallPanelPose(
  bayId: string,
  station: StationSpot | null | undefined,
): PanelPose | null {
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

/** Wall billboard plane height in world units. */
export function bayWallPanelHeight(bayId: string): number {
  return bayId === "evaluate" ? 2.55 : 1.7;
}

/**
 * Where a bay's name tag sits so the wall billboard never covers it: just
 * above the billboard's top edge, in the billboard's plane.
 */
export function bayWallLabelPose(
  bayId: string,
  station: StationSpot | null | undefined,
): Point3 | null {
  const panel = bayWallPanelPose(bayId, station);
  if (!panel) return null;
  return {
    x: panel.x,
    y: panel.y + bayWallPanelHeight(bayId) / 2 + 0.35,
    z: panel.z,
  };
}

/**
 * Spawn XYZ for a new packet (ingress, or the split for kind copies).
 */
export function packetSpawnPoint({
  isCopy,
  split,
  ingress,
  lane,
  path0,
}: {
  isCopy?: boolean;
  split?: Point3 | null;
  ingress?: Point3 | null;
  lane: number;
  path0?: Point3 | null;
}): Point3 | null {
  const spawnFrom = isCopy && split ? split : ingress;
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
