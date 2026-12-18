/**
 * Belt / pad / divert / kind-track placement plans (pure).
 * Boot builds Three meshes from these specs.
 */
import {
  SINK_STATION_IDS,
  divertAnchorBayId,
  mainChainIds,
} from "./plant_bays.js";
import { PLANT_LAYOUT, flexPlace } from "./plant_theme.js";
import { roleForId, sizeForRole } from "./plant_meshes.js";
import { beltZebraLayout } from "./belt_zebra.js";

/**
 * Area-pad descriptors for DETECT / COLLECTOR / EVALUATE / SORT.
 * @returns {Array<{ label: string, x: number, z: number, w: number, d: number, color: number, stationId: string | null }>}
 */
export function areaPadSpecs(plantStations, plantIncludesEvaluate) {
  /** @type {Array<{ label: string, x: number, z: number, w: number, d: number, color: number, stationId: string | null }>} */
  const pads = [];
  if (plantStations.detect) {
    pads.push({
      label: "DETECT",
      x: plantStations.detect.x,
      z: plantStations.detect.z,
      w: 2.4,
      d: 3.0,
      color: 0x7d8aa3,
      stationId: "detect",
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
  if (
    plantStations.Results &&
    plantStations.MultiMarked &&
    plantStations.Errors
  ) {
    const midZ =
      (plantStations.Results.z +
        plantStations.MultiMarked.z +
        plantStations.Errors.z) /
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

/**
 * Divert path polyline endpoints from hub → each sink.
 * @returns {Array<{ sinkId: string, segments: Array<[{x:number,y:number,z:number},{x:number,y:number,z:number}]> }>}
 */
export function divertPathSpecs(
  plantStations,
  divertHub,
  sinkIds = SINK_STATION_IDS,
) {
  /** @type {Array<{ sinkId: string, segments: Array<[{x:number,y:number,z:number},{x:number,y:number,z:number}]> }>} */
  const paths = [];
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
export function divertHubBlockSpec(divertHub) {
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

/**
 * Belt deck + rails + zebra mark X positions.
 * @returns {{ length: number, mid: number, zebra: ReturnType<typeof beltZebraLayout> }}
 */
export function beltDeckSpec(xMin, xMax, layout = PLANT_LAYOUT) {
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

/**
 * Kind-track XYZ positions between detect and collector.
 * @returns {Array<{ id: string, x: number, y: number, z: number }>}
 */
export function kindTrackPlacementSpecs(
  detect,
  collector,
  tracks,
  layout = PLANT_LAYOUT,
  packetY = PLANT_LAYOUT.packetY,
) {
  if (!detect || !collector || !tracks.length) return [];
  const xLerp = layout.tracks.xLerp ?? 0.5;
  const midX = detect.x + (collector.x - detect.x) * xLerp;
  const spread = layout.tracks.zSpread;
  return tracks.map((id, index) => {
    let z;
    if (tracks.length === 1) z = layout.tracks.singleZ ?? 0.95;
    else z = -spread * 0.5 + (spread * index) / (tracks.length - 1);
    return { id, x: midX, y: packetY, z };
  });
}

/**
 * Main-chain flex placement + sink XYZ + divert hub + deck x-range.
 * Does not mutate plantStations; returns a plan for boot to apply.
 */
export function beltStationPlan(
  junctionIds,
  {
    includeEvaluate = false,
    kindTracks = [],
    layout = PLANT_LAYOUT,
    packetY = PLANT_LAYOUT.packetY,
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
  /** @type {Array<{ id: string, x: number, y: number, z: number, size: { w: number, h: number, d: number } }>} */
  const stations = [];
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

  const detect = stations.find((s) => s.id === "detect");
  const collector = stations.find((s) => s.id === "collector");
  const trackSpecs = kindTrackPlacementSpecs(
    detect,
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
  const sinkZs = { Results: 0, MultiMarked: -sinkSpread, Errors: sinkSpread };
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
export function stationsToClearOnRebuild(plantStationIds, includeEvaluate) {
  return plantStationIds.filter(
    (id) =>
      id.startsWith("pp.") ||
      id.startsWith("track.") ||
      id === "interpret" ||
      (id === "evaluate" && !includeEvaluate),
  );
}
