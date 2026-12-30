/**
 * Belt / pad / divert / kind-track placement plans (pure).
 * Boot builds Three meshes from these specs.
 */
import {
  SINK_STATION_IDS,
  divertAnchorBayId,
  mainChainIds,
  NEXT_TRACK_AFTER,
} from "../domain/plantBays.ts";
import { PLANT_LAYOUT, flexPlace } from "../domain/plantTheme.ts";
import type { Point3 } from "../domain/l0Packets.ts";
import { roleForId, sizeForRole } from "./plantMeshes.ts";
import { beltZebraLayout } from "./beltZebra.ts";
import type { SinkStationId } from "../types/index.ts";

/** Station positions by id; an id may be absent from the belt. */
export type StationPositions = Readonly<Record<string, Point3 | undefined>>;

export interface AreaPadSpec {
  label: string;
  x: number;
  z: number;
  w: number;
  d: number;
  color: number;
  stationId: string | null;
}

export interface DivertPathSpec {
  sinkId: string;
  segments: [Point3, Point3][];
}

export interface TrackPlacement extends Point3 {
  id: string;
}

interface StationPlacement extends Point3 {
  id: string;
  size: { w: number; h: number; d: number };
}

/** Area-pad descriptors for DETECT / COLLECTOR / EVALUATE / SORT. */
export function areaPadSpecs(
  plantStations: StationPositions,
  plantIncludesEvaluate: boolean,
): AreaPadSpec[] {
  const pads: AreaPadSpec[] = [];
  if (plantStations.split) {
    pads.push({
      label: "SPLIT",
      x: plantStations.split.x,
      z: plantStations.split.z,
      w: 2.4,
      d: 3.0,
      color: 0x7d8aa3,
      stationId: "split",
    });
  }
  if (plantStations.collector) {
    pads.push({
      label: "COLLECTOR",
      x: plantStations.collector.x,
      z: plantStations.collector.z,
      w: 2.6,
      d: 3.2,
      color: 0x5f8f6a,
      stationId: "collector",
    });
  }
  if (plantIncludesEvaluate && plantStations.evaluate) {
    pads.push({
      label: "EVALUATE",
      x: plantStations.evaluate.x,
      z: plantStations.evaluate.z,
      w: 2.4,
      d: 3.0,
      color: 0x7a9184,
      stationId: "evaluate",
    });
  }
  if (plantStations.Results && plantStations.MultiMarked && plantStations.Errors) {
    const midZ =
      (plantStations.Results.z + plantStations.MultiMarked.z + plantStations.Errors.z) /
      3;
    const sortDepth =
      Math.max(
        Math.abs(plantStations.MultiMarked.z),
        Math.abs(plantStations.Errors.z),
      ) *
        2 +
      2.4;
    pads.push({
      label: "SORT",
      x: plantStations.Results.x,
      z: midZ,
      w: 2.8,
      d: Math.max(sortDepth, 7.2),
      color: 0x8b7355,
      stationId: null,
    });
  }
  return pads;
}

/** Divert path polyline endpoints from hub → each sink. */
export function divertPathSpecs(
  plantStations: StationPositions,
  divertHub: Point3,
  sinkIds: readonly string[] = SINK_STATION_IDS,
): DivertPathSpec[] {
  const paths: DivertPathSpec[] = [];
  for (const id of sinkIds) {
    const to = plantStations[id];
    if (!to) continue;
    const mid = {
      x: divertHub.x + (to.x - divertHub.x) * 0.45,
      y: divertHub.y,
      z: to.z * 0.35,
    };
    paths.push({
      sinkId: id,
      segments: [
        [{ x: divertHub.x, y: divertHub.y, z: divertHub.z }, mid],
        [mid, { x: to.x - 0.85, y: divertHub.y, z: to.z }],
      ],
    });
  }
  return paths;
}

/** Hub block position at the divert sorter. */
export function divertHubBlockSpec(divertHub: Point3) {
  return {
    x: divertHub.x,
    y: 0.12,
    z: 0,
    w: 1.2,
    h: 0.18,
    d: 1.4,
    color: 0x6e7377,
  };
}

/** Belt deck + rails + zebra mark X positions. */
export function beltDeckSpec(xMin: number, xMax: number, layout = PLANT_LAYOUT) {
  const length = Math.max(xMax - xMin + layout.belt.deckPad * 2, 8);
  const mid = (xMin + xMax) * 0.5;
  const zebra = beltZebraLayout({
    xMin,
    xMax,
    deckPad: layout.belt.deckPad,
    markStep: layout.belt.markStep,
  });
  return { length, mid, zebra };
}

/** Kind-bay XYZ positions between the split and the collector. */
function kindTrackPlacementSpecs(
  split: Point3 | null | undefined,
  collector: Point3 | null | undefined,
  tracks: readonly string[],
  layout = PLANT_LAYOUT,
  packetY: number = PLANT_LAYOUT.packetY,
): TrackPlacement[] {
  if (!split || !collector || !tracks.length) return [];
  const xEarly = layout.tracks.xLerp ?? 0.5;
  const xLate = layout.tracks.xLerpLate ?? xEarly;
  const lateIds = new Set(Object.values(NEXT_TRACK_AFTER));
  // A bay that follows another shares its row, one column further along.
  const previousOf = Object.fromEntries(
    Object.entries(NEXT_TRACK_AFTER).map(([from, to]) => [to, from]),
  );
  const rows = tracks.filter((id) => !lateIds.has(id));
  const spread = layout.tracks.zSpread;
  const rowZ = (id: string) => {
    const row = rows.indexOf(previousOf[id] || id);
    if (rows.length === 1) return layout.tracks.singleZ ?? 0.95;
    // The overview camera sits at +z, so the first row is the nearest one.
    return spread * 0.5 - (spread * row) / (rows.length - 1);
  };
  return tracks.map((id) => {
    const lerp = lateIds.has(id) ? xLate : xEarly;
    return {
      id,
      x: split.x + (collector.x - split.x) * lerp,
      y: packetY,
      z: rowZ(id),
    };
  });
}

/**
 * Main-chain flex placement + sink XYZ + divert hub + deck x-range.
 * Does not mutate plantStations; returns a plan for boot to apply.
 */
export function beltStationPlan(
  junctionIds: readonly string[] | null | undefined,
  {
    includeEvaluate = false,
    kindTracks = [],
    layout = PLANT_LAYOUT,
    packetY = PLANT_LAYOUT.packetY,
  }: {
    includeEvaluate?: boolean;
    kindTracks?: readonly string[];
    layout?: typeof PLANT_LAYOUT;
    packetY?: number;
  } = {},
) {
  const chainIds = mainChainIds(junctionIds, { includeEvaluate });
  const placed = flexPlace(
    chainIds.map((id) => ({ id, size: sizeForRole(roleForId(id), layout) })),
    {
      trackWidth: layout.trackWidth,
      gap: layout.gap,
      justify: layout.justify,
      pairExtra: layout.pairExtra || {},
    },
  );
  let xMin = Infinity;
  let xMax = -Infinity;
  const stations: StationPlacement[] = [];
  for (const item of placed) {
    stations.push({
      id: item.id,
      x: item.x,
      y: packetY,
      z: 0,
      size: item.size,
    });
    xMin = Math.min(xMin, item.x - item.size.w * 0.5);
    xMax = Math.max(xMax, item.x + item.size.w * 0.5);
  }

  const split = stations.find((s) => s.id === "split");
  const collector = stations.find((s) => s.id === "collector");
  const trackSpecs = kindTrackPlacementSpecs(
    split,
    collector,
    kindTracks,
    layout,
    packetY,
  );
  for (const track of trackSpecs) {
    stations.push({
      id: track.id,
      x: track.x,
      y: track.y,
      z: track.z,
      size: layout.tracks.size,
    });
    xMin = Math.min(xMin, track.x - layout.tracks.size.w * 0.5);
    xMax = Math.max(xMax, track.x + layout.tracks.size.w * 0.5);
  }

  const anchorId = divertAnchorBayId({ includeEvaluate });
  const anchor = stations.find((s) => s.id === anchorId);
  const anchorX = anchor ? anchor.x : 0;
  const divertHub = {
    x: anchorX + layout.divert.hubGap,
    y: 0.08,
    z: 0,
  };
  const sinkX = anchorX + layout.divert.sinkGap;
  const sinkSpread = layout.divert.sinkSpreadZ;
  const sinkZs: Record<SinkStationId, number> = {
    Results: 0,
    MultiMarked: -sinkSpread,
    Errors: sinkSpread,
  };
  for (const id of SINK_STATION_IDS) {
    stations.push({
      id,
      x: sinkX,
      y: 0.55,
      z: sinkZs[id],
      size: layout.sizes.sink,
    });
  }
  xMax = Math.max(xMax, divertHub.x + 0.6, sinkX + layout.sizes.sink.w * 0.5);

  return {
    stations,
    trackIds: trackSpecs.map((t) => t.id),
    divertHub,
    xMin,
    xMax,
    deck: beltDeckSpec(xMin, xMax, layout),
  };
}

/** Station ids that should be dropped before a belt rebuild. */
export function stationsToClearOnRebuild(
  plantStationIds: readonly string[],
  includeEvaluate: boolean,
) {
  return plantStationIds.filter(
    (id) =>
      id.startsWith("pp.") ||
      id.startsWith("track.") ||
      id === "interpret" ||
      (id === "evaluate" && !includeEvaluate),
  );
}
