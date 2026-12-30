import { useFrame } from "@react-three/fiber";
import { useRef } from "react";
import type * as THREE from "three";
import { beltAnimRate } from "../paint/plantAnimate.ts";
import { plantStore } from "../store/plantStore.ts";
import { tickBeltZebra } from "./beltZebra.ts";
import { Box } from "./primitives/Box.tsx";
import type { SceneRegistry } from "./sceneRegistry.ts";
import type { Topology } from "./topology.ts";
import { FRAME_ORDER } from "./useFrameStep.ts";

/** The conveyor deck, its rails and the moving zebra marks. */
export function BeltDeck({
  deck: { length, mid, zebra },
  registry,
}: {
  deck: Topology["deck"];
  registry: SceneRegistry;
}) {
  const marks = useRef<THREE.Group>(null);
  useFrame((_, delta) => {
    const rate = beltAnimRate(plantStore.getState().speed, registry.beltIntensity);
    tickBeltZebra(marks.current?.children, zebra, delta, rate);
  }, FRAME_ORDER.belt);
  return (
    <>
      <Box size={[length, 0.16, 1.4]} color={0x8d9296} position={[mid, 0.08, 0]} />
      {[0.74, -0.74].map((z) => (
        <Box
          key={z}
          size={[length, 0.22, 0.08]}
          color={0x6c7175}
          position={[mid, 0.22, z]}
        />
      ))}
      <group ref={marks}>
        {zebra.markXs.map((x) => (
          <Box
            key={x}
            size={[0.32, 0.04, 1.15]}
            color={0x74797d}
            position={[x, 0.17, 0]}
          />
        ))}
      </group>
    </>
  );
}
