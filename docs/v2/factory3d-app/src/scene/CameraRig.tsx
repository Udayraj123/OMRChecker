import { useFrame, useThree } from "@react-three/fiber";
import { useLayoutEffect } from "react";
import type * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { publish } from "../store/plantStore.ts";
import { createFreeFly } from "./freeFly.ts";
import { OVERVIEW } from "./overview.ts";
import type { SceneRegistry } from "./sceneRegistry.ts";
import { FRAME_ORDER } from "./useFrameStep.ts";

/** Orbit and free-fly controls on the canvas camera, plus the plant's tweens. */
export function CameraRig({ registry }: { registry: SceneRegistry }) {
  const get = useThree((state) => state.get);

  useLayoutEffect(() => {
    const { gl, camera: hostCamera } = get();
    const camera = hostCamera as THREE.PerspectiveCamera;
    const orbit = new OrbitControls(camera, gl.domElement);
    orbit.target.copy(OVERVIEW.target);
    orbit.enableDamping = true;
    orbit.maxPolarAngle = Math.PI * 0.48;
    const freeFly = createFreeFly({
      camera,
      orbit,
      domElement: gl.domElement,
      onChange: (on) => {
        publish({ freeFly: on });
      },
    });
    registry.rig = {
      camera,
      canvas: gl.domElement,
      orbit,
      freeFly,
      overview: OVERVIEW,
      resetView() {
        freeFly.exit();
        orbit.enabled = true;
        camera.position.copy(OVERVIEW.position);
        orbit.target.copy(OVERVIEW.target);
        camera.fov = OVERVIEW.fov;
        camera.updateProjectionMatrix();
      },
    };
    return () => {
      freeFly.exit();
      orbit.dispose();
      registry.rig = null;
    };
  }, [get, registry]);

  useFrame((_, delta) => {
    registry.steps?.camera();
    registry.rig?.freeFly.update(delta);
  }, FRAME_ORDER.camera);
  // OrbitControls re-aims the camera at its target every update; fly mode owns it.
  useFrame(() => {
    if (registry.rig && !registry.rig.freeFly.isActive()) registry.rig.orbit.update();
  }, FRAME_ORDER.orbit);
  return null;
}
