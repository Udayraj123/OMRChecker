import { useEffect, useState } from "react";
import * as THREE from "three";

export type Paint = (context: CanvasRenderingContext2D) => void;

/** A canvas painted once on mount, and the texture showing it. */
export function useCanvasTexture(width: number, height: number, paint: Paint) {
  const [surface] = useState(() => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d")!;
    paint(context);
    return { context, texture: new THREE.CanvasTexture(canvas) };
  });
  useEffect(
    () => () => {
      surface.texture.dispose();
    },
    [surface],
  );
  return surface;
}
