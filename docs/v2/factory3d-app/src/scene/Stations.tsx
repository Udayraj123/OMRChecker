import { useCallback } from "react";
import type * as THREE from "three";
import { IngressHood } from "./IngressHood.tsx";
import { paintBadge } from "./plantMeshes.ts";
import { Box } from "./primitives/Box.tsx";
import { CanvasSprite } from "./primitives/CanvasSprite.tsx";
import { TextSprite } from "./primitives/TextSprite.tsx";
import { useCanvasTexture } from "./primitives/useCanvasTexture.ts";
import { useRegistered } from "./primitives/useRegistered.ts";
import type { SceneRegistry } from "./sceneRegistry.ts";
import type { StationSpec } from "./topology.ts";

/** The occupancy count in front of a station; hidden until the plant shows it. */
function Badge({
  id,
  position,
  registry,
}: {
  id: string;
  position: [number, number, number];
  registry: SceneRegistry;
}) {
  const { context, texture } = useCanvasTexture(128, 128, (canvas) => {
    paintBadge(canvas, "0");
  });
  const ref = useCallback(
    (sprite: THREE.Sprite | null) => {
      if (!sprite) return undefined;
      registry.badges.set(id, {
        sprite,
        count: 0,
        paint(text) {
          context.clearRect(0, 0, 128, 128);
          paintBadge(context, text);
          texture.needsUpdate = true;
        },
      });
      return () => {
        registry.badges.delete(id);
      };
    },
    [registry, id, context, texture],
  );
  return (
    <CanvasSprite
      ref={ref}
      texture={texture}
      position={position}
      scale={[0.72, 0.72, 1]}
      visible={false}
    />
  );
}

/** A station block with its label and badge; the plant paints its state. */
function Station({ spec, registry }: { spec: StationSpec; registry: SceneRegistry }) {
  const { id, label, position, size, color, userData } = spec;
  const block = useRegistered(registry.stations, id);
  const tag = useRegistered(registry.stationLabels, id);
  return (
    <>
      <Box
        ref={block}
        size={[size.w, size.h, size.d]}
        color={color}
        position={[position.x, position.y, position.z]}
        userData={userData}
      />
      <TextSprite
        ref={tag}
        text={label}
        position={[position.x, size.h + 0.72, position.z]}
        scale={[2.6, 0.58, 1]}
      />
      <Badge
        id={id}
        position={[position.x, size.h + 0.42, position.z + size.d * 0.52]}
        registry={registry}
      />
      {id === "ingress" && <IngressHood station={spec} registry={registry} />}
    </>
  );
}

export function Stations({
  stations,
  registry,
}: {
  stations: readonly StationSpec[];
  registry: SceneRegistry;
}) {
  return stations.map((spec) => (
    <Station key={spec.id} spec={spec} registry={registry} />
  ));
}
