/** How the station blocks, labels and badges show occupancy and chute flashes. */
import { selectedBayId } from "../../domain/location.ts";
import type { FrameView } from "../pool.ts";
import * as THREE from "three";
import {
  SINK_STATION_IDS,
  STAGE_BAYS,
  isCollectorBay,
  isKindBay,
} from "../../domain/plantBays.ts";
import type { BoxMesh, SceneRegistry } from "../sceneRegistry.ts";
import type { ProjectedL0State, SinkStationId } from "../../types/index.ts";
import { colorForId } from "./plantLooks.ts";

const CHUTE_FLASH_MS = 650;
const SINK_EMISSIVE: Partial<Record<SinkStationId, number>> = {
  Results: 0x2f5d50,
  MultiMarked: 0x8a5a12,
};
const OTHER_SINK_EMISSIVE = 0x8b2e2e;

/** Stations that pulse with occupancy, and the emissive colour of each. */
function pulseColor(id: string) {
  if (id === STAGE_BAYS.split) return 0x1d4e89;
  if (isCollectorBay(id)) return 0x166534;
  if (id === "evaluate") return 0x5b21b6;
  if (isKindBay(id)) return colorForId(id);
  if (id.startsWith("pp.")) return 0x334155;
  return id === "ingress" ? 0x57534e : null;
}

/** Three builds opaque and see-through shaders apart, so a change recompiles. */
function setSeeThrough(material: BoxMesh["material"], seeThrough: boolean) {
  if (material.transparent === seeThrough) return;
  material.transparent = seeThrough;
  material.needsUpdate = true;
}

function paintPulsing(
  mesh: BoxMesh,
  {
    id,
    inside,
    load,
    intensity,
    inRoom,
    dimmed,
  }: {
    id: string;
    inside: number;
    load: number;
    intensity: number;
    inRoom: boolean;
    dimmed: boolean;
  },
) {
  const pulse = 1 + Math.min(inside + load * 0.05, 8) * 0.04 + intensity * 0.06;
  mesh.scale.set(
    pulse * (inRoom ? 1.08 : 1),
    (1 + Math.min(inside, 4) * 0.06 + intensity * 0.12) * (inRoom ? 1.12 : 1),
    pulse * (inRoom ? 1.08 : 1),
  );
  mesh.material.emissive = new THREE.Color(pulseColor(id)!);
  let glow = Math.min(0.65, 0.05 + inside * 0.18 + load * 0.008 + intensity * 0.12);
  if (inRoom) glow = Math.min(0.95, glow + 0.35);
  if (dimmed) glow *= 0.25;
  mesh.material.emissiveIntensity = glow;
  mesh.material.opacity = dimmed ? 0.45 : 1;
  setSeeThrough(mesh.material, dimmed);
}

function paintStatic(mesh: BoxMesh, dimmed: boolean) {
  mesh.material.opacity = dimmed ? 0.4 : 1;
  setSeeThrough(mesh.material, dimmed);
  if (dimmed) mesh.material.emissiveIntensity = 0.02;
}

export function createStations({
  registry,
}: {
  registry: Pick<
    SceneRegistry,
    "stations" | "stationLabels" | "badges" | "beltIntensity"
  >;
}) {
  const { stations: meshes, stationLabels: labels, badges } = registry;
  const flashUntil: Record<string, number | undefined> = {
    Results: 0,
    MultiMarked: 0,
    Errors: 0,
  };

  function setBadgeCount(id: string, count: number) {
    const badge = badges.get(id);
    if (!badge) return;
    if (badge.count !== count) {
      badge.count = Math.max(count, 0);
      if (count > 0) badge.paint(String(count));
    }
    badge.sprite.visible = count > 0;
  }

  function paintSinks(occupancy: Readonly<Record<string, number>>) {
    const now = performance.now();
    for (const sink of SINK_STATION_IDS) {
      const mesh = meshes.get(sink);
      if (!mesh) continue;
      const flashing = now < flashUntil[sink]!;
      const inside = occupancy[sink] || 0;
      mesh.material.emissive = new THREE.Color(
        SINK_EMISSIVE[sink] ?? OTHER_SINK_EMISSIVE,
      );
      mesh.material.emissiveIntensity = flashing
        ? 0.85
        : Math.min(0.45, 0.05 + inside * 0.2);
      mesh.scale.setScalar(flashing ? 1.12 : 1 + Math.min(inside, 4) * 0.04);
    }
  }

  /** Pulse, dim and badge every station for the sheets at the cursor. */
  function paint(
    state: ProjectedL0State,
    { selectedBayId, cursor }: { selectedBayId: string | null; cursor: number },
  ) {
    const occupancy = state.occupancy || {};
    for (const [id, mesh] of meshes) {
      const inRoom = selectedBayId === id;
      const dimmed = Boolean(selectedBayId) && !inRoom;
      const tag = labels.get(id);
      if (tag) tag.visible = !dimmed;
      if (pulseColor(id) === null) {
        paintStatic(mesh, dimmed);
        continue;
      }
      const loadKey = isCollectorBay(id) ? "collector" : id;
      const carriesFields =
        id === STAGE_BAYS.split || isCollectorBay(id) || id === "evaluate";
      paintPulsing(mesh, {
        id,
        inside: occupancy[id] || 0,
        load: carriesFields ? state.bayLoad[loadKey] || state.bayLoad[id] || 0 : 0,
        intensity: state.intensity,
        inRoom,
        dimmed,
      });
    }
    if (state.lastRouted?.seq === cursor) {
      const { destination } = state.lastRouted;
      if (flashUntil[destination] !== undefined) {
        flashUntil[destination] = performance.now() + CHUTE_FLASH_MS;
      }
    }
    paintSinks(occupancy);
    for (const id of meshes.keys()) {
      const hiddenByRoom = selectedBayId && selectedBayId !== id;
      setBadgeCount(id, hiddenByRoom ? 0 : occupancy[id] || 0);
    }
  }

  return {
    meshes,
    labels,
    paint,
    apply({ viewState, location, cursor }: FrameView) {
      registry.beltIntensity = viewState.beltScale;
      paint(viewState, { selectedBayId: selectedBayId(location), cursor });
    },
  };
}

export type Stations = ReturnType<typeof createStations>;
