import { useMemo, type Ref } from "react";
import type * as THREE from "three";

/** A camera-facing sprite showing a canvas texture. */
export function CanvasSprite({
  texture,
  position,
  scale,
  visible,
  ref,
}: {
  texture: THREE.CanvasTexture;
  position: [number, number, number];
  scale: [number, number, number];
  visible?: boolean;
  ref?: Ref<THREE.Sprite>;
}) {
  // Constructor arguments: a `map` prop would retag the texture as sRGB.
  const material = useMemo(
    (): [THREE.SpriteMaterialParameters] => [{ map: texture, transparent: true }],
    [texture],
  );
  return (
    <sprite
      ref={ref}
      position={position}
      scale={scale}
      {...(visible !== undefined && { visible })}
    >
      <spriteMaterial args={material} />
    </sprite>
  );
}
