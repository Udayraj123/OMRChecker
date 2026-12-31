/** The default view of the whole plant. */
import * as THREE from "three";

export const OVERVIEW = {
  position: new THREE.Vector3(-3.2, 10.2, 12.4),
  target: new THREE.Vector3(0.4, 0.3, 0),
  fov: 42,
};

export function createOverviewCamera() {
  const camera = new THREE.PerspectiveCamera(OVERVIEW.fov, 1, 0.1, 100);
  camera.position.copy(OVERVIEW.position);
  return camera;
}
