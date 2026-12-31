import { useCallback } from "react";
import type * as THREE from "three";
import type { SceneRegistry } from "./sceneRegistry.ts";
import { useFrameStep } from "./useFrameStep.ts";

/** A group for imperatively pooled objects (packets, flights, room set), moved by one step. */
export function FrameLayer({
  registry,
  layer,
  step,
  visible = true,
}: {
  registry: SceneRegistry;
  layer: "innerLayer" | "flightLayer" | "roomLayer";
  step: "packets" | "flights" | "room";
  visible?: boolean;
}) {
  const ref = useCallback(
    (group: THREE.Group | null) => {
      if (!group) return undefined;
      registry[layer] = group;
      return () => {
        registry[layer] = null;
      };
    },
    [registry, layer],
  );
  useFrameStep(registry, step);
  return <group ref={ref} visible={visible} />;
}
