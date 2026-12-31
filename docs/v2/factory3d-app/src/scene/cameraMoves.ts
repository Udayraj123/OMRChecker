/** Tweened camera flights between the overview, bay rooms and span blocks. */
import * as THREE from "three";
import {
  roomPoseForEntity,
  roomPoseForStation,
  tickCameraTween,
  type CameraTween,
} from "./cameraRoom.ts";
import type { sizeForRole } from "./plantMeshes.ts";
import type { CameraRigHandle } from "./sceneRegistry.ts";
import type { BayWalls } from "./pools/bayWalls.ts";
import type { PlantLayout } from "./plantLayout.ts";
import type { Stations } from "./pools/stations.ts";
import { PLANT_LAYOUT } from "../domain/plantTheme.ts";

type StationSize = ReturnType<typeof sizeForRole>;

export function createCameraMoves({
  stage,
  stations,
  walls,
  layout,
}: {
  stage: Pick<CameraRigHandle, "camera" | "orbit" | "freeFly" | "overview">;
  stations: Pick<Stations, "meshes">;
  walls: Pick<BayWalls, "panels">;
  layout: Pick<PlantLayout, "positions" | "includesEvaluate">;
}) {
  const { camera, orbit, freeFly, overview } = stage;
  let tween: CameraTween | null = null;

  function flyTo(
    toPos: THREE.Vector3,
    toTarget: THREE.Vector3,
    { duration = 780, fov = null }: { duration?: number; fov?: number | null } = {},
  ) {
    freeFly.exit();
    tween = {
      t0: performance.now(),
      duration,
      fromPos: camera.position.clone(),
      toPos: toPos.clone(),
      fromTarget: orbit.target.clone(),
      toTarget: toTarget.clone(),
      fromFov: camera.fov,
      toFov: fov == null ? camera.fov : fov,
    };
    orbit.enabled = false;
  }

  function poseForStation(stationId: string) {
    const mesh = stations.meshes.get(stationId);
    const panel = walls.panels.get(stationId);
    return roomPoseForStation({
      meshPos: mesh ? mesh.position : null,
      meshSize: mesh && (mesh.userData.size as StationSize),
      fallbackPos: layout.positions[stationId] || null,
      panelPos: panel ? panel.mesh.position : null,
      stationId,
      plantIncludesEvaluate: layout.includesEvaluate,
      layout: PLANT_LAYOUT,
    });
  }

  return {
    poseForStation,
    flyToOverview: ({ duration = 720 } = {}) => {
      flyTo(overview.position, overview.target, {
        duration,
        fov: overview.fov,
      });
    },
    enterBayRoom: (stationId: string) => {
      const pose = poseForStation(stationId);
      flyTo(pose.cam, pose.lookAt, { duration: 860, fov: pose.fov });
    },
    /** Fly to a span block, or to the fixed drill view when it has none. */
    flyToSpan(mesh: THREE.Object3D | "" | null | undefined) {
      const pose = mesh
        ? roomPoseForEntity(mesh.position)
        : {
            cam: new THREE.Vector3(-1.6, 5.2, 7.2),
            lookAt: new THREE.Vector3(0.2, 0.8, 0),
            fov: 36,
          };
      flyTo(pose.cam, pose.lookAt, { duration: 720, fov: pose.fov });
    },
    tick(now: number) {
      if (tween && !tickCameraTween(tween, camera, orbit, now)) tween = null;
    },
    cancel() {
      tween = null;
    },
    get busy() {
      return tween !== null;
    },
  };
}

export type CameraMoves = ReturnType<typeof createCameraMoves>;
