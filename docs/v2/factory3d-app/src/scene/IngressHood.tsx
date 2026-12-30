import { useCallback } from "react";
import type { BeamMesh, SceneRegistry } from "./sceneRegistry.ts";
import { Box } from "./primitives/Box.tsx";
import type { StationSpec } from "./topology.ts";

/** Flatbed / laser OMR scanner hood over the ingress pad. */
export function IngressHood({
  station: { position, size },
  registry,
}: {
  station: StationSpec;
  registry: SceneRegistry;
}) {
  const beam = useCallback(
    (mesh: BeamMesh | null) => {
      if (!mesh) return undefined;
      registry.scanner = { beam: mesh, depth: size.d };
      return () => {
        registry.scanner = null;
      };
    },
    [registry, size.d],
  );
  return (
    <group position={[position.x, 0, position.z]}>
      <Box
        size={[size.w * 0.92, 0.12, size.d * 0.55]}
        color={0x334155}
        position={[0, size.h + 0.55, -size.d * 0.05]}
      />
      <Box
        size={[0.08, 0.55, 0.08]}
        color={0x475569}
        position={[-size.w * 0.35, size.h + 0.28, -size.d * 0.15]}
      />
      <mesh ref={beam} position={[0, size.h + 0.08, size.d * 0.15]}>
        <boxGeometry args={[size.w * 0.78, 0.03, 0.06]} />
        <meshBasicMaterial color={0xef4444} transparent opacity={0.85} />
      </mesh>
    </group>
  );
}
