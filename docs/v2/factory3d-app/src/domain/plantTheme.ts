/**
 * Shared plant layout + stream theme (SOLID: one place for hardcodes).
 * Mirrors chute / stage / track colors already used in boot + routeEncoding.
 */

import type { Sprite } from "three";

/** Literal keys stay `number`; other ids may be looked up and may miss. */
function lookupTable<T extends Record<string, number>>(
  table: T,
): Readonly<T & Record<string, number | undefined>> {
  return Object.freeze(table);
}

/** Belt / station layout knobs consumed by the plant layout. */
export const PLANT_LAYOUT = Object.freeze({
  packetY: 0.82,
  justify: "space-evenly",
  gap: 2.15,
  trackWidth: 26,
  /** Extra clear span between the split and the collector for kind bays. */
  pairExtra: lookupTable({ "split|collector": 4.6 }),
  sizes: Object.freeze({
    source: Object.freeze({ w: 1.7, h: 0.55, d: 1.7 }),
    bay: Object.freeze({ w: 1.85, h: 0.55, d: 1.85 }),
    junction: Object.freeze({ w: 1.1, h: 0.4, d: 1.1 }),
    sink: Object.freeze({ w: 1.7, h: 0.55, d: 1.7 }),
  }),
  colors: lookupTable({
    ingress: 0xa8a29a,
    split: 0x7d8aa3,
    collector: 0x5f8f6a,
    fields: 0x5f8f6a,
    answers: 0x5f8f6a,
    interpret: 0x5f8f6a,
    evaluate: 0x7a9184,
    junction: 0x5b6b82,
    "track.bubbles_detect": 0x38bdf8,
    "track.bubbles_interpret": 0x0ea5e9,
    "track.ocr": 0xfbbf24,
    "track.barcode": 0xf472b6,
    Results: 0x2f5d50,
    MultiMarked: 0x8a5a12,
    Errors: 0x8b2e2e,
  }),
  // All three chutes share one sink X (extra gap past the divert hub).
  // Results on the belt centerline; MultiMarked/Errors further off-axis.
  // sinkGap ≈20% further from the divert split than the prior 5.15.
  divert: Object.freeze({
    hubGap: 2.6,
    sinkGap: 6.18,
    sinkSpreadZ: 4.8,
  }),
  /** Kind tracks sit at equal distance from the split (shared midX); equal Z steps. */
  tracks: Object.freeze({
    zSpread: 3.55,
    xLerp: 0.36,
    xLerpLate: 0.68,
    singleZ: 1.55,
    size: Object.freeze({ w: 1.05, h: 0.38, d: 1.05 }),
  }),
  belt: Object.freeze({ deckPad: 2.2, markStep: 0.78 }),
  streams: Object.freeze({
    flightS: 0.85,
    arcY: 0.72,
    noiseAmp: 0.28,
    maxActive: 18,
    fontPx: 28,
    scaleX: 1.85,
    scaleY: 0.42,
    outlinePx: 0,
  }),
});

/**
 * ≤30 colors drawn from existing plant / chute / phase constants
 * (no new brand palette). Used for field-string label tints.
 */
export const STREAM_LABEL_PALETTE = Object.freeze(
  [
    PLANT_LAYOUT.colors["track.bubbles_detect"],
    PLANT_LAYOUT.colors["track.ocr"],
    PLANT_LAYOUT.colors["track.barcode"],
    PLANT_LAYOUT.colors.Results,
    PLANT_LAYOUT.colors.MultiMarked,
    PLANT_LAYOUT.colors.Errors,
    0x1f4e79, // packet in-flight (routeEncoding)
    PLANT_LAYOUT.colors.collector,
    PLANT_LAYOUT.colors.split,
    PLANT_LAYOUT.colors.evaluate,
    PLANT_LAYOUT.colors.ingress,
    PLANT_LAYOUT.colors.junction,
    0x1d4e89, // PassWave detect
    0x0f766e, // PassWave reduce
    0x166534, // PassWave interpret
    0x854d0e, // PassWave produce
    0x6b21a8, // PassWave analytics
    0x38bdf8,
    0x0ea5e9,
    0x0284c7,
    0xfbbf24,
    0xf59e0b,
    0xd97706,
    0xf472b6,
    0xec4899,
    0x2f5d50,
    0x3f7d68,
    0x8a5a12,
    0x8b2e2e,
    0x5b6b82,
  ].slice(0, 30),
);

export function hash01(seed: number): number {
  const n = Math.sin(Number(seed) * 12.9898) * 43758.5453;
  return n - Math.floor(n);
}

/** Stable index into STREAM_LABEL_PALETTE from an arbitrary string/number seed. */
function hashToPaletteIndex(
  seed: string | number | null | undefined,
  palette: readonly number[] = STREAM_LABEL_PALETTE,
): number {
  const text = String(seed ?? "");
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const size = palette.length || 1;
  return Math.abs(h) % size;
}

export function hashToPaletteHex(
  seed: string | number | null | undefined,
  palette: readonly number[] = STREAM_LABEL_PALETTE,
): string {
  const rgb = palette[hashToPaletteIndex(seed, palette)] ?? 0x1f4e79;
  return `#${rgb.toString(16).padStart(6, "0")}`;
}

/** CSS flex-like main-axis placement for fixed-size items. */
export function flexPlace<T extends { id: string; size: { w: number } }>(
  items: readonly T[],
  {
    trackWidth,
    gap,
    justify,
    pairExtra = {},
  }: {
    trackWidth: number;
    gap: number;
    justify: string;
    pairExtra?: Readonly<Record<string, number | undefined>>;
  },
): (T & { x: number; index: number })[] {
  const widths = items.map((item) => item.size.w);
  const content = widths.reduce((sum, w) => sum + w, 0);
  const extras: number[] = [];
  for (let i = 0; i < items.length - 1; i += 1) {
    const key = `${items[i]!.id}|${items[i + 1]!.id}`;
    extras.push(Number(pairExtra[key]) || 0);
  }
  const extraSum = extras.reduce((sum, n) => sum + n, 0);
  const minGaps = Math.max(items.length - 1, 0) * gap + extraSum;
  const needed = content + minGaps;
  const track = Math.max(trackWidth, needed);
  const free = track - content - extraSum;
  let spacing;
  if (justify === "space-between" && items.length > 1) {
    spacing = free / (items.length - 1);
  } else if (justify === "space-evenly" && items.length > 0) {
    spacing = free / (items.length + 1);
  } else {
    spacing = gap;
  }
  spacing = Math.max(spacing, gap);
  const used =
    content +
    spacing * Math.max(items.length - 1, 0) +
    extraSum +
    (justify === "space-evenly" ? spacing * 2 : 0);
  let cursor = -used * 0.5 + (justify === "space-evenly" ? spacing : 0);
  return items.map((item, index) => {
    const x = cursor + item.size.w * 0.5;
    const after = index < extras.length ? extras[index]! : 0;
    cursor += item.size.w + spacing + after;
    return { ...item, x, index };
  });
}

/** Dispose a Three.Sprite (map + material) without throwing. */
export function disposeSprite(sprite: Sprite | null | undefined): void {
  if (!sprite) return;
  if (sprite.parent) sprite.parent.remove(sprite);
  const material = sprite.material;
  if (material) {
    if (material.map) material.map.dispose();
    material.dispose();
  }
}
