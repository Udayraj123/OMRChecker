import { useState } from "react";
import type { AreaPadSpec } from "./beltLayout.ts";
import { Box } from "./primitives/Box.tsx";
import { TextSprite } from "./primitives/TextSprite.tsx";
import { useRegistered } from "./primitives/useRegistered.ts";
import type { BoxMesh } from "./sceneRegistry.ts";

/** A floor pad naming a plant area, with an invisible hit volume for picking. */
function AreaPad({
  spec: { label, x, z, w, d, color, stationId },
  hits,
}: {
  spec: AreaPadSpec;
  hits: Map<string, BoxMesh>;
}) {
  const hit = useRegistered(hits, stationId);
  const [userData] = useState(() => ({
    kind: "station",
    stationId,
    role: "bayPad",
    size: { w, d },
  }));
  return (
    <>
      <Box size={[w, 0.02, d]} color={color} position={[x, 0.01, z]} opacity={0.22} />
      <TextSprite
        text={label}
        color="#334155"
        position={[x, 0.28, z - d * 0.42]}
        scale={[1.35, 0.42, 1]}
      />
      {/* Invisible volume so DETECT/EVALUATE pads beat nearby pp.* junctions. */}
      {stationId && (
        <Box
          ref={hit}
          size={[w, 1.15, d]}
          color={0xffffff}
          position={[x, 0.58, z]}
          opacity={0}
          depthWrite={false}
          userData={userData}
        />
      )}
    </>
  );
}

export function AreaPads({
  pads,
  hits,
}: {
  pads: readonly AreaPadSpec[];
  hits: Map<string, BoxMesh>;
}) {
  return pads.map((spec) => <AreaPad key={spec.label} spec={spec} hits={hits} />);
}
