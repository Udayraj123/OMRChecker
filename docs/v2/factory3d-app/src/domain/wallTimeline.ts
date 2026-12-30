/** Events clustered into equal wall-clock slots, for the real-time timeline. */
import type { FactoryEvent } from "../types/index.ts";

const MAX_SLOTS = 120;

interface WallDot {
  /** Slot start, in ms after the first event. */
  startMs: number;
  count: number;
  /** Where seeking to this dot lands. */
  lastSeq: number;
}

export interface WallTimelineModel {
  totalMs: number;
  slotMs: number;
  dots: WallDot[];
}

const wallMs = (event: FactoryEvent) => {
  const ms = typeof event.ts === "string" ? Date.parse(event.ts) : Number.NaN;
  return Number.isFinite(ms) ? ms : null;
};

function firstWallMs(events: readonly FactoryEvent[]) {
  let first = Infinity;
  for (const event of events) first = Math.min(first, wallMs(event) ?? Infinity);
  return first;
}

/** The smallest 1, 2 or 5 step (in ms) that needs no more than MAX_SLOTS slots. */
function slotFor(totalMs: number) {
  for (let decade = 1; ; decade *= 10) {
    for (const step of [decade, 2 * decade, 5 * decade]) {
      if (totalMs / step <= MAX_SLOTS) return step;
    }
  }
}

export function wallTimeline(
  events: readonly FactoryEvent[],
): WallTimelineModel | null {
  const first = firstWallMs(events);
  if (first === Infinity) return null;
  const timed = events.flatMap((event) => {
    const ms = wallMs(event);
    return ms == null ? [] : [{ offset: ms - first, seq: event.seq || 0 }];
  });
  const totalMs = timed.reduce((max, { offset }) => Math.max(max, offset), 0);
  const slotMs = slotFor(totalMs);
  const slots = new Map<number, WallDot>();
  for (const { offset, seq } of timed) {
    const startMs = Math.floor(offset / slotMs) * slotMs;
    const dot = slots.get(startMs) ?? { startMs, count: 0, lastSeq: seq };
    dot.count += 1;
    dot.lastSeq = Math.max(dot.lastSeq, seq);
    slots.set(startMs, dot);
  }
  const dots = [...slots.values()].sort((a, b) => a.startMs - b.startMs);
  return { totalMs, slotMs, dots };
}

/** Ms of wall time reached once the events up to `cursor` have run. */
export function wallTimeAt(events: readonly FactoryEvent[], cursor: number) {
  const first = firstWallMs(events);
  let reached = 0;
  for (const event of events) {
    const ms = wallMs(event);
    if (ms != null && (event.seq || 0) <= cursor) {
      reached = Math.max(reached, ms - first);
    }
  }
  return reached;
}
