/** Everything rebuilt with the plant for a trace, as data for the scene (pure). */
import * as THREE from "three";
import type { Point3 } from "../domain/l0Packets.ts";
import { SPLIT_ENTRY_TRACK_IDS, nextBayAfter } from "../domain/plantBays.ts";
import {
  areaPadSpecs,
  beltDeckSpec,
  divertHubBlockSpec,
  divertPathSpecs,
  type AreaPadSpec,
  type beltStationPlan,
} from "./beltLayout.ts";
import { colorForId, roleForId, sizeForRole } from "./plantMeshes.ts";
import { shortStationLabel } from "../domain/plantBays.ts";

export interface StationSpec {
  id: string;
  label: string;
  position: Point3;
  size: { w: number; h: number; d: number };
  color: number;
  userData: {
    kind: "station";
    stationId: string;
    role: string;
    size: StationSpec["size"];
  };
}

export interface SegmentSpec {
  size: [number, number, number];
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  color: number;
}

export interface Topology {
  /** A new generation remounts every mesh, so no paint state carries over. */
  generation: number;
  stations: StationSpec[];
  edges: SegmentSpec[];
  deck: ReturnType<typeof beltDeckSpec>;
  diverts: SegmentSpec[];
  hub: ReturnType<typeof divertHubBlockSpec>;
  pads: AreaPadSpec[];
}

type Positions = Readonly<Record<string, THREE.Vector3 | undefined>>;

const X_AXIS = new THREE.Vector3(1, 0, 0);

/** A box lying along `from`→`to`. */
function segment(
  from: THREE.Vector3,
  to: THREE.Vector3,
  height: number,
  depth: number,
  color: number,
): SegmentSpec {
  const delta = new THREE.Vector3().subVectors(to, from);
  return {
    size: [Math.max(delta.length(), 0.2), height, depth],
    position: from.clone().add(to).multiplyScalar(0.5),
    quaternion: new THREE.Quaternion().setFromUnitVectors(
      X_AXIS,
      delta.clone().normalize(),
    ),
    color,
  };
}

/** The belt edges through the kind bays. */
function trackEdges(positions: Positions, tracks: readonly string[]) {
  const edges: SegmentSpec[] = [];
  const { split, collector } = positions;
  if (!split || !collector) return edges;
  const addEdge = (from: THREE.Vector3, to: THREE.Vector3, color: number) =>
    edges.push(
      segment(from.clone().setY(0.1), to.clone().setY(0.1), 0.06, 0.28, color),
    );
  for (const id of tracks) {
    const track = positions[id];
    if (!track) continue;
    const color = colorForId(id);
    if (SPLIT_ENTRY_TRACK_IDS.includes(id)) addEdge(split, track, color);
    const next = positions[nextBayAfter(id)];
    if (next) addEdge(track, next, color);
  }
  return edges;
}

function divertSegments(positions: Positions, hub: Point3) {
  const vector = ({ x, y, z }: Point3) => new THREE.Vector3(x, y, z);
  return divertPathSpecs(positions, hub).flatMap((path) =>
    path.segments.map(([from, to]) =>
      segment(vector(from), vector(to), 0.1, 0.55, colorForId(path.sinkId)),
    ),
  );
}

function station(id: string, { x, z }: Point3): StationSpec {
  const role = id.startsWith("track.") ? "track" : roleForId(id);
  const size = sizeForRole(role);
  return {
    id,
    label: shortStationLabel(id),
    position: { x, y: size.h * 0.5, z },
    size,
    color: colorForId(id),
    userData: { kind: "station", stationId: id, role, size },
  };
}

export function buildTopology({
  generation,
  plan,
  positions,
  includeEvaluate,
}: {
  generation: number;
  plan: ReturnType<typeof beltStationPlan>;
  positions: Positions;
  includeEvaluate: boolean;
}): Topology {
  return {
    generation,
    stations: plan.stations.map((placed) => station(placed.id, placed)),
    edges: trackEdges(positions, plan.trackIds),
    deck: beltDeckSpec(plan.xMin, plan.xMax),
    diverts: divertSegments(positions, plan.divertHub),
    hub: divertHubBlockSpec(plan.divertHub),
    pads: areaPadSpecs(positions, includeEvaluate),
  };
}
