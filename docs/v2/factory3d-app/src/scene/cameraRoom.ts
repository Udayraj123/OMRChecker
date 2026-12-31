/**
 * Bay-room camera poses and tween sampling.
 * Boot owns OrbitControls / cameraTween state; this module is pure math.
 */
import * as THREE from "three";
import {
  isBubblesInterpretBay,
  isCollectorBay,
  isKindBay,
} from "../domain/plantBays.ts";
import { PLANT_LAYOUT } from "../domain/plantTheme.ts";

/** Shift of the bubbles room's view target toward the floor in front of the wall. */
const FLOOR_AIM_OFFSET = new THREE.Vector3(0, -0.9, 1.2);

export interface CameraTween {
  t0: number;
  duration: number;
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
  fromFov: number;
  toFov: number;
}

function easeInOutCubic(t: number) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

export function roomPoseForStation({
  meshPos,
  meshSize,
  fallbackPos,
  panelPos,
  stationId,
  plantIncludesEvaluate,
  layout = PLANT_LAYOUT,
}: {
  /** Station mesh position and size, when the station has a mesh. */
  meshPos?: THREE.Vector3 | null;
  meshSize?: { w: number; h: number; d: number } | null;
  fallbackPos?: { x: number; z: number } | null;
  /** Bay activity billboard. */
  panelPos?: THREE.Vector3 | null;
  stationId: string;
  plantIncludesEvaluate: boolean;
  layout?: typeof PLANT_LAYOUT;
}) {
  const size = meshSize || layout.sizes.bay;
  const origin = meshPos
    ? meshPos.clone()
    : new THREE.Vector3(fallbackPos?.x || 0, size.h * 0.5, fallbackPos?.z || 0);
  // Prefer the bay activity billboard when present — that is the "room" wall.
  const wallPos =
    panelPos &&
    (isCollectorBay(stationId) ||
      isKindBay(stationId) ||
      (stationId === "evaluate" && plantIncludesEvaluate))
      ? panelPos
      : null;
  const hasWall = Boolean(wallPos);
  const lookAt = wallPos ? wallPos.clone() : origin.clone().setY(size.h * 0.85);
  // Pull back + wider FOV so the full wall (all worker panels) stays in frame.
  const isEvaluate = stationId === "evaluate";
  const hasFloor = hasWall && isBubblesInterpretBay(stationId);
  const back = isEvaluate ? 4.6 : hasFloor ? 5.6 : 3.8;
  const lift = isEvaluate ? 1.45 : hasFloor ? 3.0 : 1.35;
  // Bubbles room: aim between the wall and the floor set in front of it.
  const aim = hasFloor ? lookAt.clone().add(FLOOR_AIM_OFFSET) : lookAt;
  const cam = aim.clone().add(new THREE.Vector3(-0.35, lift, back));
  return {
    cam,
    lookAt: aim,
    wall: lookAt,
    fov: hasWall ? (isEvaluate ? 42 : 40) : 40,
  };
}

export function roomPoseForEntity(meshPos: THREE.Vector3) {
  const lookAt = meshPos.clone().add(new THREE.Vector3(0, 0.15, 0));
  const cam = lookAt.clone().add(new THREE.Vector3(-1.1, 2.4, 3.6));
  return { cam, lookAt, fov: 36 };
}

/** Sample cameraTween into camera/orbit. Returns true while still running. */
export function tickCameraTween(
  tween: CameraTween | null | undefined,
  camera: THREE.PerspectiveCamera,
  orbit: { target: THREE.Vector3; enabled: boolean },
  now: number,
): boolean {
  if (!tween) return false;
  const u = Math.min(1, (now - tween.t0) / tween.duration);
  const e = easeInOutCubic(u);
  camera.position.lerpVectors(tween.fromPos, tween.toPos, e);
  orbit.target.lerpVectors(tween.fromTarget, tween.toTarget, e);
  camera.fov = tween.fromFov + (tween.toFov - tween.fromFov) * e;
  camera.updateProjectionMatrix();
  if (u >= 1) {
    orbit.enabled = true;
    return false;
  }
  return true;
}
