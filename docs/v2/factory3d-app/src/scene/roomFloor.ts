// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

/**
 * The collector-room floor: the sheet image under a grid of field tiles, tinted
 * by pace. Textures are capped at FLOOR_MAX_EDGE and released on dispose.
 */
import * as THREE from "three";
import type { FieldPace } from "../domain/interpretChoreography.ts";
import { type FieldGeometry, floorPoint } from "../domain/roomLayout.ts";

export const FLOOR_MAX_EDGE = 1024;
const FALLBACK_EDGE = 256;
/** Field-tile margin as a share of the longer floor-texture edge. */
const FIELD_TILE_PADDING = 0.004;
/** World gap between a field's front edge and where the character stands. */
const STANDING_GAP = 0.14;

export function fitFloorSize(
  width: number,
  height: number,
  maxEdge: number = FLOOR_MAX_EDGE,
): { width: number; height: number } {
  if (!(width > 0) || !(height > 0) || !Number.isFinite(width + height)) {
    return { width: FALLBACK_EDGE, height: FALLBACK_EDGE };
  }
  const scale = Math.min(1, maxEdge / Math.max(width, height));
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
  };
}

/** World-unit footprint for an image aspect, longest side = `edge`. */
export function fitFloorWorldSize(
  imageWidth: number,
  imageHeight: number,
  edge: number,
): { width: number; depth: number } {
  const longest = Math.max(imageWidth, imageHeight) || 1;
  return {
    width: (imageWidth / longest) * edge,
    depth: (imageHeight / longest) * edge,
  };
}

export interface TileGrid {
  cols: number;
  rows: number;
  center(index: number): { x: number; z: number };
}

/** Row-major tiles centred on the origin of a `floorWidth` × `floorDepth` floor. */
export function layoutTiles(
  count: number,
  floorWidth: number,
  floorDepth: number,
): TileGrid {
  const total = Math.max(1, count);
  const cols = Math.max(
    1,
    Math.ceil(Math.sqrt((total * floorWidth) / Math.max(floorDepth, 1e-6))),
  );
  const rows = Math.ceil(total / cols);
  const tileW = floorWidth / cols;
  const tileD = floorDepth / rows;
  return {
    cols,
    rows,
    center(index: number) {
      if (count <= 0) return { x: 0, z: 0 };
      const col = index % cols;
      const row = Math.floor(index / cols);
      return {
        x: -floorWidth / 2 + tileW * (col + 0.5),
        z: -floorDepth / 2 + tileD * (row + 0.5),
      };
    },
  };
}

/** A canvas; the event target base is what three's texture types accept. */
export interface CanvasLike extends EventTarget {
  width: number;
  height: number;
  getContext(kind: "2d"): CanvasRenderingContext2D | null;
}

const PACE_TINT: Readonly<Record<FieldPace, string | null>> = {
  think: "rgba(250, 204, 21, 0.55)",
  quick: "rgba(34, 197, 94, 0.35)",
  normal: null,
};

export interface RoomFloor {
  group: THREE.Group;
  /** World size of the floor. */
  size: { width: number; depth: number };
  setSheetImage(image: CanvasImageSource & { width: number; height: number }): void;
  /** Tint each field's footprint; fields without geometry fall back to a grid cell. */
  setTiles(
    paces: readonly FieldPace[],
    current: number,
    geometries?: readonly (FieldGeometry | null)[],
  ): void;
  /** Where a field sits on the floor (its bubbles' centre). */
  tileCenter(index: number): { x: number; z: number };
  /** Where the character stands to work a field: just in front of its bubbles. */
  standingSpot(index: number): { x: number; z: number };
  dispose(): void;
}

export function createRoomFloor(
  makeCanvas: (width: number, height: number) => CanvasLike,
  worldEdge = 3.4,
): RoomFloor {
  let size = { width: worldEdge, depth: worldEdge };
  let grid = layoutTiles(1, size.width, size.depth);
  let paces: readonly FieldPace[] = [];
  let current = 0;
  let geometries: readonly (FieldGeometry | null)[] = [];

  const group = new THREE.Group();
  group.name = "room-floor";
  const sheetCanvas = makeCanvas(FALLBACK_EDGE, FALLBACK_EDGE);
  const tileCanvas = makeCanvas(FALLBACK_EDGE, FALLBACK_EDGE);
  const newTexture = (canvas: CanvasLike) => new THREE.CanvasTexture(canvas);
  let sheetTexture = newTexture(sheetCanvas);
  let tileTexture = newTexture(tileCanvas);
  const geometry = new THREE.PlaneGeometry(1, 1);
  const sheetMaterial = new THREE.MeshBasicMaterial({ map: sheetTexture });
  const tileMaterial = new THREE.MeshBasicMaterial({
    map: tileTexture,
    transparent: true,
    depthWrite: false,
  });
  const sheetPlane = new THREE.Mesh(geometry, sheetMaterial);
  const tilePlane = new THREE.Mesh(geometry, tileMaterial);
  for (const plane of [sheetPlane, tilePlane]) {
    plane.rotation.x = -Math.PI / 2;
  }
  sheetPlane.position.y = 0.01;
  tilePlane.position.y = 0.012;
  group.add(sheetPlane, tilePlane);

  function fillSheetCanvas(fill: (ctx: CanvasRenderingContext2D) => void): void {
    const ctx = sheetCanvas.getContext("2d");
    if (ctx) fill(ctx);
    sheetTexture.needsUpdate = true;
  }
  fillSheetCanvas((ctx) => {
    ctx.fillStyle = "#334155";
    ctx.fillRect(0, 0, sheetCanvas.width, sheetCanvas.height);
  });

  function applySize(): void {
    for (const plane of [sheetPlane, tilePlane]) {
      plane.scale.set(size.width, size.depth, 1);
    }
  }
  applySize();

  /** Pixel box of a field's tile: its bubble bounds, else its grid cell. */
  function tileBox(
    index: number,
    width: number,
    height: number,
    cellW: number,
    cellH: number,
  ): { x: number; y: number; w: number; h: number } {
    const bounds = geometries[index]?.bounds;
    if (!bounds) {
      return {
        x: (index % grid.cols) * cellW,
        y: Math.floor(index / grid.cols) * cellH,
        w: cellW,
        h: cellH,
      };
    }
    const pad = Math.max(width, height) * FIELD_TILE_PADDING;
    return {
      x: bounds.uMin * width - pad,
      y: bounds.vMin * height - pad,
      w: (bounds.uMax - bounds.uMin) * width + pad * 2,
      h: (bounds.vMax - bounds.vMin) * height + pad * 2,
    };
  }

  function paintTiles(): void {
    const ctx = tileCanvas.getContext("2d");
    if (!ctx) return;
    const { width, height } = tileCanvas;
    ctx.clearRect(0, 0, width, height);
    const tileW = width / grid.cols;
    const tileH = height / grid.rows;
    paces.forEach((pace, index) => {
      const tint = PACE_TINT[pace];
      const box = tileBox(index, width, height, tileW, tileH);
      if (tint) {
        ctx.fillStyle = tint;
        ctx.fillRect(box.x, box.y, box.w, box.h);
      }
      if (index === current) {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.95)";
        ctx.lineWidth = Math.max(2, Math.min(box.w, box.h) * 0.08);
        ctx.strokeRect(box.x, box.y, box.w, box.h);
      }
    });
    tileTexture.needsUpdate = true;
  }

  function setSheetImage(
    image: CanvasImageSource & { width: number; height: number },
  ): void {
    const fit = fitFloorSize(image.width, image.height);
    sheetCanvas.width = fit.width;
    sheetCanvas.height = fit.height;
    tileCanvas.width = fit.width;
    tileCanvas.height = fit.height;
    // GPU storage keeps its first size, so a resized canvas needs fresh textures.
    sheetTexture.dispose();
    tileTexture.dispose();
    sheetTexture = newTexture(sheetCanvas);
    tileTexture = newTexture(tileCanvas);
    sheetMaterial.map = sheetTexture;
    tileMaterial.map = tileTexture;
    sheetMaterial.needsUpdate = true;
    tileMaterial.needsUpdate = true;
    fillSheetCanvas((ctx) => {
      ctx.drawImage(image, 0, 0, fit.width, fit.height);
    });
    size = fitFloorWorldSize(fit.width, fit.height, worldEdge);
    grid = layoutTiles(paces.length, size.width, size.depth);
    applySize();
    paintTiles();
  }

  function setTiles(
    next: readonly FieldPace[],
    currentIndex: number,
    nextGeometries: readonly (FieldGeometry | null)[] = [],
  ): void {
    paces = next;
    current = currentIndex;
    geometries = nextGeometries;
    grid = layoutTiles(paces.length, size.width, size.depth);
    paintTiles();
  }

  function tileCenter(index: number): { x: number; z: number } {
    const geometry = geometries[index];
    return geometry ? floorPoint(geometry.center, size) : grid.center(index);
  }

  function standingSpot(index: number): { x: number; z: number } {
    const geometry = geometries[index];
    if (!geometry) return grid.center(index);
    const centre = floorPoint(geometry.center, size);
    const front = floorPoint({ u: 0, v: geometry.bounds.vMax }, size).z;
    return { x: centre.x, z: front + STANDING_GAP };
  }

  function dispose(): void {
    sheetTexture.dispose();
    tileTexture.dispose();
    geometry.dispose();
    sheetMaterial.dispose();
    tileMaterial.dispose();
  }

  return {
    group,
    get size() {
      return size;
    },
    setSheetImage,
    setTiles,
    tileCenter,
    standingSpot,
    dispose,
  };
}
