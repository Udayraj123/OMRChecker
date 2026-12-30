import type { Ref } from "react";
import type * as THREE from "three";
import { paintLabel } from "../plantMeshes.ts";
import { CanvasSprite } from "./CanvasSprite.tsx";
import { useCanvasTexture } from "./useCanvasTexture.ts";

/** A boxed text label; the text is fixed for the life of the sprite. */
export function TextSprite({
  text,
  color,
  position,
  scale,
  ref,
}: {
  text: string;
  color?: string;
  position: [number, number, number];
  scale: [number, number, number];
  ref?: Ref<THREE.Sprite>;
}) {
  const { texture } = useCanvasTexture(320, 72, (context) => {
    paintLabel(context, text, color);
  });
  return <CanvasSprite ref={ref} texture={texture} position={position} scale={scale} />;
}
