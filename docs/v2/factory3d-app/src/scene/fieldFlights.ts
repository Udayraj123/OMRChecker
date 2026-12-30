/**
 * Collector field-string flights — label sprites and parabolic tick.
 * Boot owns the sprite list / spawn keys and calls these with layout deps.
 */
import * as THREE from "three";
import {
  PLANT_LAYOUT,
  STREAM_LABEL_PALETTE,
  disposeSprite,
  hash01,
  hashToPaletteHex,
} from "../domain/plantTheme.ts";

export interface FlightToken {
  seq?: number;
  track: string;
  fieldId?: string | null;
  text: string;
}

type StreamConfig = Partial<Record<keyof typeof PLANT_LAYOUT.streams, number>>;

export interface StreamLayout {
  streams?: StreamConfig;
}

export interface FlightUserData {
  streamKey: string;
  start: THREE.Vector3;
  end: THREE.Vector3;
  progress: number;
  duration: number;
  arcY: number;
  noiseAmp: number;
  noisePhase: number;
  noiseFreq: number;
  seed: number;
  /** Opacity before the fade-out; the default suits belt labels. */
  peakOpacity?: number;
}

const LABEL_OUTLINE_COLOR = "#0f172a";

export function streamKey(token: FlightToken) {
  return `${token.seq}|${token.track}|${token.fieldId || ""}|${token.text}`;
}

export function createFieldStringLabelSprite(
  text: string,
  seed: string | number,
  layout: StreamLayout = PLANT_LAYOUT,
) {
  const cfg: StreamConfig = layout.streams || {};
  const fontPx = cfg.fontPx ?? 28;
  const canvas = document.createElement("canvas");
  canvas.width = 384;
  canvas.height = 80;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = hashToPaletteHex(seed, STREAM_LABEL_PALETTE);
  ctx.font = `700 ${fontPx}px sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const label = String(text).slice(0, 28);
  if (cfg.outlinePx) {
    ctx.strokeStyle = LABEL_OUTLINE_COLOR;
    ctx.lineWidth = cfg.outlinePx;
    ctx.lineJoin = "round";
    ctx.strokeText(label, canvas.width / 2, canvas.height / 2);
  }
  ctx.fillText(label, canvas.width / 2, canvas.height / 2);
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: new THREE.CanvasTexture(canvas),
      transparent: true,
      depthWrite: false,
    }),
  );
  sprite.scale.set(cfg.scaleX ?? 1.85, cfg.scaleY ?? 0.42, 1);
  return sprite;
}

/** Drop spawn keys / sprites whose token seq is past the scrub cursor. */
export function pruneFieldFlightsPastCursor(
  sprites: THREE.Sprite[],
  spawnedKeys: Set<string>,
  cursorSeq: number,
  dispose: (sprite: THREE.Sprite) => void = disposeSprite,
) {
  for (const key of [...spawnedKeys]) {
    const seq = Number(String(key).split("|")[0]);
    if (Number.isFinite(seq) && seq > cursorSeq) spawnedKeys.delete(key);
  }
  for (let i = sprites.length - 1; i >= 0; i -= 1) {
    const sprite = sprites[i]!;
    const seq = Number(String(sprite.userData?.streamKey || "").split("|")[0]);
    if (Number.isFinite(seq) && seq > cursorSeq) {
      dispose(sprite);
      sprites.splice(i, 1);
    }
  }
}

/** Advance parabolic flights toward the collector; remove finished sprites. */
export function tickFieldStringFlights(
  sprites: THREE.Sprite[],
  spawnedKeys: Set<string>,
  dt: number,
  layout: StreamLayout = PLANT_LAYOUT,
  dispose: (sprite: THREE.Sprite) => void = disposeSprite,
): void {
  const cfg: StreamConfig = layout.streams || {};
  for (let i = sprites.length - 1; i >= 0; i -= 1) {
    const sprite = sprites[i]!;
    const ud: Partial<FlightUserData> | undefined = sprite.userData;
    if (!ud?.start || !ud.end) continue;
    ud.progress = Math.min(
      1,
      (ud.progress || 0) + dt / Math.max(0.05, ud.duration || 0.85),
    );
    const t = ud.progress;
    const ease = t * t * (3 - 2 * t);
    const pos = ud.start.clone().lerp(ud.end, ease);
    // Parabola up then down; lateral noise decays toward the collector.
    const arc = 4 * t * (1 - t) * (ud.arcY || 0.72);
    const noiseFade = (1 - t) * (1 - t);
    const amp = (ud.noiseAmp ?? 0.28) * noiseFade;
    const phase = (ud.noisePhase || 0) + t * (ud.noiseFreq || 3) * Math.PI * 2;
    pos.y += arc + Math.sin(phase) * amp * 0.35;
    pos.z += Math.cos(phase * 1.37) * amp;
    pos.x += Math.sin(phase * 0.71) * amp * 0.45;
    sprite.position.copy(pos);
    const fade = t > 0.72 ? Math.max(0, 1 - (t - 0.72) / 0.28) : 1;
    sprite.material.opacity = (ud.peakOpacity ?? 0.95) * fade;
    if (t >= 1) {
      dispose(sprite);
      sprites.splice(i, 1);
      // Keep key so scrubbing forward does not re-spawn the same token.
    }
  }
  // Cap stale keys when scrubbing far ahead without holding sprites.
  if (spawnedKeys.size > (cfg.maxActive ?? 18) * 8) {
    spawnedKeys.clear();
    for (const sprite of sprites) {
      if (sprite.userData?.streamKey)
        spawnedKeys.add(sprite.userData.streamKey as string);
    }
  }
}

/** Build userData for a new flight from track → collector. */
export function flightUserData(
  token: FlightToken,
  start: THREE.Vector3,
  end: THREE.Vector3,
  layout: StreamLayout = PLANT_LAYOUT,
): FlightUserData {
  const cfg: StreamConfig = layout.streams || {};
  const seed = (token.seq || 0) * 17 + (token.fieldId || "").length * 3;
  return {
    streamKey: streamKey(token),
    start,
    end,
    progress: 0,
    duration: (cfg.flightS ?? 0.85) * (0.85 + hash01(seed) * 0.4),
    arcY: (cfg.arcY ?? 0.72) * (0.75 + hash01(seed + 1) * 0.5),
    noiseAmp: cfg.noiseAmp ?? 0.28,
    noisePhase: hash01(seed + 2) * Math.PI * 2,
    noiseFreq: 2.2 + hash01(seed + 3) * 2.4,
    seed,
  };
}
