/**
 * Station / belt mesh builders — labels, badges, roles, and BoxGeometry helpers.
 * Boot owns Maps/scene lifetime; this module builds materials and meshes.
 */
import * as THREE from "three";
import { SINK_STATION_IDS, isCollectorBay, isFieldsBay } from "./plant_bays.js";
import { PLANT_LAYOUT } from "./plant_theme.js";

export function meshMaterial(color, extra = {}) {
  return new THREE.MeshStandardMaterial({
    color,
    roughness: extra.roughness ?? 0.82,
    metalness: extra.metalness ?? 0.04,
  });
}

/** Create a box mesh at `pos` and add it to `parent`. */
export function boxMesh(w, h, d, color, pos, parent) {
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    meshMaterial(color),
  );
  mesh.position.copy(pos);
  parent.add(mesh);
  return mesh;
}

export function labelSprite(text, color = "#1f2a33") {
  const canvas = document.createElement("canvas");
  canvas.width = 320;
  canvas.height = 72;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(236,236,236,0.94)";
  ctx.fillRect(8, 8, 304, 56);
  ctx.strokeStyle = "#b8bcc0";
  ctx.strokeRect(8.5, 8.5, 303, 55);
  ctx.fillStyle = color;
  ctx.font = "600 22px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, 160, 38);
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
export function badgeSprite(text, color = "#1f4e79") {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d");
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
  ctx.fillText(String(text), 64, 68);
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(canvas),
      transparent: true,
    }),
  );
  sprite.scale.set(0.72, 0.72, 1);
  return sprite;
}

export function shortStationLabel(id) {
  if (id.startsWith("pp.")) return id.replace(/^pp\./, "").replace(/_/g, " ");
  if (id.startsWith("track.")) return id.replace(/^track\./, "");
  if (isCollectorBay(id) || isFieldsBay(id)) return "collector";
  return id;
}

export function roleForId(id) {
  if (id === "ingress") return "source";
  if (id.startsWith("pp.")) return "junction";
  if (id.startsWith("track.")) return "track";
  if (SINK_STATION_IDS.includes(id)) return "sink";
  return "bay";
}

export function sizeForRole(role, layout = PLANT_LAYOUT) {
  if (role === "source") return layout.sizes.source;
  if (role === "junction") return layout.sizes.junction;
  if (role === "track") return layout.tracks.size;
  if (role === "sink") return layout.sizes.sink;
  return layout.sizes.bay;
}

export function colorForId(id, layout = PLANT_LAYOUT) {
  if (layout.colors[id] != null) return layout.colors[id];
  if (id.startsWith("pp.")) return layout.colors.junction;
  return 0x64748b;
}

/**
 * Oriented track/divert segment along X, then rotated to match `from`→`to`.
 * @returns {THREE.Mesh}
 */
export function edgeSegmentMesh(from, to, color, opts = {}) {
  const height = opts.height ?? 0.06;
  const depth = opts.depth ?? 0.28;
  const y = opts.y ?? 0.1;
  const a = from.clone().setY(y);
  const b = to.clone().setY(y);
  const delta = new THREE.Vector3().subVectors(b, a);
  const length = Math.max(delta.length(), 0.2);
  const parent = opts.parent;
  const mesh = boxMesh(
    length,
    height,
    depth,
    color,
    a.clone().add(b).multiplyScalar(0.5),
    parent,
  );
  mesh.quaternion.setFromUnitVectors(
    new THREE.Vector3(1, 0, 0),
    delta.clone().normalize(),
  );
  if (opts.opacity != null) {
    mesh.material.transparent = true;
    mesh.material.opacity = opts.opacity;
  }
  return mesh;
}
