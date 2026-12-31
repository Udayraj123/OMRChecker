/**
 * Faceplate / event-log pure helpers — wall clock, step ms, virtualized window
 * and the rows the event log renders.
 */

import type { FactoryEvent } from "../types/index.ts";

interface EventLogWindow {
  start: number;
  visible: number;
  slice: FactoryEvent[];
  padTop: number;
  padBottom: number;
  total: number;
  rowH: number;
}

interface EventLogWindowOptions {
  cursorSeq?: number;
  followLatest?: boolean;
  playing?: boolean;
  viewH?: number;
  rowH?: number;
}

/** Local HH:MM:SS.mmm for HUD; full ISO stays in the title attribute. */
export function formatWallClock(iso: string | number | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const pad = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
}

export function maxWallTs(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): string | null {
  let max: string | null = null;
  for (const event of eventsUpTo || []) {
    const ts = event?.ts;
    if (typeof ts !== "string" || !ts) continue;
    if (max == null || ts > max) max = ts;
  }
  return max;
}

export function formatStepMs(step: { ms: number } | null | undefined) {
  if (!step) return "—";
  if (step.ms < 1000) return `${step.ms} ms`;
  return `${(step.ms / 1000).toFixed(3)} s`;
}

/** Virtualized event-log window around follow-latest or scrub cursor. */
function computeEventLogWindow(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
  {
    cursorSeq,
    followLatest,
    playing,
    viewH = 220,
    rowH = 22,
  }: EventLogWindowOptions = {},
): EventLogWindow {
  const visible = Math.max(8, Math.ceil(viewH / rowH) + 4);
  const all = eventsUpTo || [];
  const total = all.length;
  let start = 0;
  if (followLatest || playing) {
    start = Math.max(0, total - visible);
  } else {
    const cursorIdx = all.findIndex(
      (event) => cursorSeq !== undefined && (event.seq || 0) >= cursorSeq,
    );
    const idx = cursorIdx >= 0 ? cursorIdx : total - 1;
    start = Math.max(0, Math.min(total - visible, idx - Math.floor(visible / 2)));
  }
  const slice = all.slice(start, start + visible);
  const padTop = start * rowH;
  const padBottom = Math.max(0, (total - start - slice.length) * rowH);
  return { start, visible, slice, padTop, padBottom, total, rowH };
}

function eventLogMetaText(
  cursorSeq: number,
  window: Pick<EventLogWindow, "total" | "start" | "slice">,
) {
  const { total, start, slice } = window;
  return total
    ? `seq ≤ ${cursorSeq} · showing ${start + 1}–${start + slice.length} / ${total}`
    : "no events";
}

export function eventLogRowClassName(isCurrent: boolean, animIdle: boolean) {
  return (
    "event-log-row" +
    (isCurrent ? " current" : "") +
    (isCurrent && animIdle ? " anim-idle" : "")
  );
}

function animDotTitle(isCurrent: boolean, animIdle: boolean) {
  if (!isCurrent) return "";
  return animIdle ? "anim idle" : "anim settling";
}

export interface EventLogRow {
  key: number;
  seq: number | null;
  seqText: string;
  status: string;
  kind: string;
  sheet: string;
  title: string;
  dotTitle: string;
  current: boolean;
}

export interface EventLogModel {
  meta: string;
  padTop: number;
  padBottom: number;
  rows: EventLogRow[];
  /** Keep the newest row in view. */
  pinBottom: boolean;
  viewH: number;
}

export function eventLogModel(
  eventsUpTo: readonly FactoryEvent[],
  {
    cursorSeq,
    followLatest,
    playing,
    viewH,
    animIdle,
  }: {
    cursorSeq: number;
    followLatest: boolean;
    playing: boolean;
    viewH: number;
    animIdle: boolean;
  },
): EventLogModel {
  const view = computeEventLogWindow(eventsUpTo, {
    cursorSeq,
    followLatest,
    playing,
    viewH,
  });
  return {
    meta: eventLogMetaText(cursorSeq, view),
    padTop: view.padTop,
    padBottom: view.padBottom,
    pinBottom: followLatest || playing,
    viewH,
    rows: view.slice.map((event, index) => {
      const current = (event.seq || 0) === cursorSeq;
      return {
        key: event.seq ?? -(view.start + index + 1),
        seq: event.seq ?? null,
        seqText: String(event.seq ?? "?"),
        status: String(event.status || ""),
        kind: String(event.kind || ""),
        sheet: event.sheet_id ? String(event.sheet_id) : "—",
        title: `${event.kind || ""} · ${event.sheet_id || ""} · seq ${event.seq ?? "?"}`,
        dotTitle: animDotTitle(current, animIdle),
        current,
      };
    }),
  };
}
