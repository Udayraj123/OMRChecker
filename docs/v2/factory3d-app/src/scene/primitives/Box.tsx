import type { Ref } from "react";
import type * as THREE from "three";
import type { BoxMesh } from "../sceneRegistry.ts";

/** A matte box, the building block of the plant. */
export function Box({
  size,
  color,
  position,
  quaternion,
  opacity,
  depthWrite,
  userData,
  ref,
}: {
  size: [number, number, number];
  color: number;
  position?: THREE.Vector3 | [number, number, number];
  quaternion?: THREE.Quaternion;
  /** Set to make the box see-through. */
  opacity?: number;
  depthWrite?: boolean;
  userData?: object;
  ref?: Ref<BoxMesh>;
}) {
  return (
    <mesh
      ref={ref}
      {...(position && { position })}
      {...(quaternion && { quaternion })}
      {...(userData && { userData })}
    >
      <boxGeometry args={size} />
      <meshStandardMaterial
        color={color}
        roughness={0.82}
        metalness={0.04}
        {...(opacity !== undefined && { transparent: true, opacity })}
        {...(depthWrite !== undefined && { depthWrite })}
      />
    </mesh>
  );
}
