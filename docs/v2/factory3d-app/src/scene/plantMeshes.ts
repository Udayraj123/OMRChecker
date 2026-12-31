/**
 * Station looks: roles, sizes, colours, label and badge painting, and materials
 * for pooled meshes.
 */
import * as THREE from "three";
import { SINK_STATION_IDS } from "../domain/plantBays.ts";
import { PLANT_LAYOUT } from "../domain/plantTheme.ts";

export function meshMaterial(
  color: THREE.ColorRepresentation,
  extra: { roughness?: number; metalness?: number } = {},
) {
  return new THREE.MeshStandardMaterial({
    color,
    roughness: extra.roughness ?? 0.82,
    metalness: extra.metalness ?? 0.04,
  });
}

export function paintLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  color = "#1f2a33",
) {
  ctx.fillStyle = "rgba(236,236,236,0.94)";
  ctx.fillRect(8, 8, 304, 56);
  ctx.strokeStyle = "#b8bcc0";
  ctx.strokeRect(8.5, 8.5, 303, 55);
  ctx.fillStyle = color;
  ctx.font = "600 22px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 160, 38);
}

/** A label sprite for pooled objects; stations use the TextSprite component. */
export function labelSprite(text: string) {
  const canvas = document.createElement("canvas");
  canvas.width = 320;
  canvas.height = 72;
  paintLabel(canvas.getContext("2d")!, text);
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(canvas),
      transparent: true,
    }),
  );
  sprite.scale.set(2.6, 0.58, 1);
  return sprite;
}

/** Squarish occupancy badge: larger type, tight pad. */
export function paintBadge(
  ctx: CanvasRenderingContext2D,
  text: string,
  color = "#1f4e79",
) {
  const pad = 6;
  ctx.fillStyle = "rgba(236,236,236,0.96)";
  ctx.fillRect(pad, pad, 128 - pad * 2, 128 - pad * 2);
  ctx.strokeStyle = "#b8bcc0";
  ctx.lineWidth = 3;
  ctx.strokeRect(pad + 0.5, pad + 0.5, 128 - pad * 2 - 1, 128 - pad * 2 - 1);
  ctx.fillStyle = color;
  ctx.font = "700 64px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 64, 68);
}

export type StationRole = "source" | "junction" | "track" | "sink" | "bay";

export function roleForId(id: string): StationRole {
  if (id === "ingress") return "source";
  if (id.startsWith("pp.")) return "junction";
  if (id.startsWith("track.")) return "track";
  if (SINK_STATION_IDS.some((sinkId) => sinkId === id)) return "sink";
  return "bay";
}

export function sizeForRole(role: string, layout = PLANT_LAYOUT) {
  if (role === "source") return layout.sizes.source;
  if (role === "junction") return layout.sizes.junction;
  if (role === "track") return layout.tracks.size;
  if (role === "sink") return layout.sizes.sink;
  return layout.sizes.bay;
}

export function colorForId(id: string, layout = PLANT_LAYOUT): number {
  if (layout.colors[id] != null) return layout.colors[id];
  if (id.startsWith("pp.")) return layout.colors.junction;
  return 0x64748b;
}
