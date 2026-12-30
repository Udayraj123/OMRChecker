/**
 * Animation clock for the wall painters.
 *
 * Painters never read the time or hold their own timestamps: they ask the
 * panel's ledger how far an animation has progressed. The first read of a key
 * starts it, so a new threshold value (a new key) plays again and a repaint of
 * the same value does not. This module is the only place that reads the time.
 */

export type AnimationKind =
  | "globalThreshold"
  | "secondThreshold"
  | "detectLocalThreshold"
  | "detectSplitMean"
  | "flipbookLocalThreshold"
  | "evaluateCombo"
  | "previewIntro";

export interface AnimationSpec {
  readonly durationMs: number;
  /** Wait before the animation starts after its key is first seen. */
  readonly delayMs: number;
}

export const ANIMATION_SPECS: Readonly<Record<AnimationKind, AnimationSpec>> = {
  globalThreshold: { durationMs: 900, delayMs: 0 },
  secondThreshold: { durationMs: 900, delayMs: 190 },
  detectLocalThreshold: { durationMs: 600, delayMs: 0 },
  detectSplitMean: { durationMs: 525, delayMs: 0 },
  flipbookLocalThreshold: { durationMs: 675, delayMs: 0 },
  evaluateCombo: { durationMs: 750, delayMs: 0 },
  previewIntro: { durationMs: 1320, delayMs: 0 },
};

const DEFAULT_MAX_ENTRIES = 48;

export type ClockReader = () => number;

export interface AnimLedger {
  /**
   * Progress of the animation for `key`: negative while its delay runs,
   * 0 to 1 while it plays, and 1 once finished. Starts the animation on the
   * first read of a key.
   */
  progress(kind: AnimationKind, key: string): number;
  /** Start time of the animation for `key`, starting it on the first read. */
  birthOf(kind: AnimationKind, key: string): number;
  /** True while any started animation is still waiting or playing. */
  isAnimating(): boolean;
  now(): number;
  /** Forget every animation, for example after a seek. */
  clear(): void;
}

export function createAnimLedger(
  readClock: ClockReader = () => performance.now(),
  maxEntries: number = DEFAULT_MAX_ENTRIES,
): AnimLedger {
  const births = new Map<string, number>();
  let latestEnd = 0;

  function birthOf(kind: AnimationKind, key: string): number {
    const entryKey = `${kind}|${key}`;
    const existing = births.get(entryKey);
    if (existing !== undefined) return existing;
    const birth = readClock();
    births.set(entryKey, birth);
    const { durationMs, delayMs } = ANIMATION_SPECS[kind];
    latestEnd = Math.max(latestEnd, birth + delayMs + durationMs);
    if (births.size > maxEntries) {
      const oldest = births.keys().next().value;
      if (oldest !== undefined) births.delete(oldest);
    }
    return birth;
  }

  return {
    progress(kind, key) {
      const birth = birthOf(kind, key);
      const { durationMs, delayMs } = ANIMATION_SPECS[kind];
      return Math.min(1, (readClock() - birth - delayMs) / durationMs);
    },
    birthOf,
    isAnimating: () => readClock() < latestEnd,
    now: readClock,
    clear() {
      births.clear();
      latestEnd = 0;
    },
  };
}
