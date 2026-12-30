import { useFrame } from "@react-three/fiber";
import type { FrameSteps, SceneRegistry } from "./sceneRegistry.ts";

/** Order within a frame; all negative, so R3F still renders after them. */
export const FRAME_ORDER = {
  belt: -90,
  packets: -80,
  room: -70,
  flights: -60,
  overlays: -50,
  hover: -40,
  camera: -30,
  indicator: -20,
  orbit: -10,
} as const;

/** Run one of the plant's per-frame steps once the plant is mounted. */
export function useFrameStep(registry: SceneRegistry, step: keyof FrameSteps) {
  useFrame((state, delta) => {
    registry.steps?.[step](delta, state.clock.elapsedTime);
  }, FRAME_ORDER[step]);
}
