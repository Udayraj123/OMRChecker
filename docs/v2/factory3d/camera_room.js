/**
 * Bay-room camera poses and tween sampling.
 * Boot owns OrbitControls / cameraTween state; this module is pure math.
 */
import * as THREE from "three";
import { isFieldsBay } from "./plant_bays.js";
import { PLANT_LAYOUT } from "./plant_theme.js";

export function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
}

/**
 * @param {object} opts
 * @param {THREE.Vector3 | null} opts.meshPos station mesh position
 * @param {{ w: number, h: number, d: number } | null} opts.meshSize
 * @param {THREE.Vector3 | null} opts.fallbackPos plantStations[id]
 * @param {THREE.Vector3 | null} opts.panelPos bay activity billboard
 * @param {string} opts.stationId
 * @param {boolean} opts.plantIncludesEvaluate
 * @param {typeof PLANT_LAYOUT} [opts.layout]
 */
export function roomPoseForStation({
  meshPos,
  meshSize,
  fallbackPos,
  panelPos,
  stationId,
  plantIncludesEvaluate,
  layout = PLANT_LAYOUT,
}) {
  const size = meshSize || layout.sizes.bay;
  const origin = meshPos
    ? meshPos.clone()
    : new THREE.Vector3(
        (fallbackPos && fallbackPos.x) || 0,
        size.h * 0.5,
        (fallbackPos && fallbackPos.z) || 0,
      );
  // Prefer the bay activity billboard when present — that is the "room" wall.
  const hasWall = Boolean(
    panelPos &&
    (stationId === "detect" ||
      isFieldsBay(stationId) ||
      String(stationId).startsWith("track.") ||
      (stationId === "evaluate" && plantIncludesEvaluate)),
  );
  const lookAt = hasWall
    ? panelPos.clone()
    : origin.clone().setY(size.h * 0.85);
  // Pull back + wider FOV so the full wall (all worker panels) stays in frame.
  const isEvaluate = stationId === "evaluate";
  const back = isEvaluate ? 4.6 : 3.8;
  const lift = isEvaluate ? 1.45 : 1.35;
  const cam = lookAt.clone().add(new THREE.Vector3(-0.35, lift, back));
  return { cam, lookAt, fov: hasWall ? (isEvaluate ? 42 : 40) : 40 };
}

export function roomPoseForEntity(meshPos) {
  const lookAt = meshPos.clone().add(new THREE.Vector3(0, 0.15, 0));
  const cam = lookAt.clone().add(new THREE.Vector3(-1.1, 2.4, 3.6));
  return { cam, lookAt, fov: 36 };
}

/**
 * Sample cameraTween into camera/orbit. Returns true while still running.
 * @param {object} tween
 * @param {THREE.PerspectiveCamera} camera
 * @param {{ target: THREE.Vector3, enabled: boolean }} orbit
 * @param {number} now
 * @returns {boolean} stillTweening
 */
export function tickCameraTween(tween, camera, orbit, now) {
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

export function setRoomFaceplateClass(on) {
  const el = document.getElementById("faceplate");
  if (el) el.classList.toggle("room", Boolean(on));
}
