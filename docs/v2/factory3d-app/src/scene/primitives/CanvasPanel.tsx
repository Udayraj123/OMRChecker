import { useMemo, useState } from "react";
import type * as THREE from "three";
import type { PanelMesh, PanelSpec } from "../sceneRegistry.ts";
import { useRegistered } from "./useRegistered.ts";

/** A flat canvas-textured wall; the plant paints, poses and highlights it. */
export function CanvasPanel({
  spec: { bayId, texture, plane, side, depthWrite, renderOrder },
  meshes,
}: {
  spec: PanelSpec;
  meshes: Map<string, PanelMesh>;
}) {
  const ref = useRegistered(meshes, bayId);
  const [userData] = useState(() => ({ kind: "bayPanel", stationId: bayId }));
  // Constructor arguments: a `map` prop would retag the texture as sRGB.
  const material = useMemo(
    (): [THREE.MeshBasicMaterialParameters] => [
      {
        map: texture,
        transparent: true,
        ...(side !== undefined && { side }),
        ...(depthWrite !== undefined && { depthWrite }),
      },
    ],
    [texture, side, depthWrite],
  );
  return (
    <mesh
      ref={ref}
      userData={userData}
      {...(renderOrder !== undefined && { renderOrder })}
    >
      <planeGeometry args={plane} />
      <meshBasicMaterial args={material} />
    </mesh>
  );
}
