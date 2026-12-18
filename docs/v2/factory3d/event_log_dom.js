/**
 * Faceplate / event-log pure helpers — wall clock, step ms, virtualized window.
 * Boot owns DOM ids and click handlers; this module formats and slices.
 */

/** Local HH:MM:SS.mmm for HUD; full ISO stays in the title attribute. */
export function formatWallClock(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
}

export function maxWallTs(eventsUpTo) {
  let max = null;
  for (const event of eventsUpTo || []) {
    const ts = event && event.ts;
    if (typeof ts !== "string" || !ts) continue;
    if (max == null || ts > max) max = ts;
  }
  return max;
}

export function formatStepMs(step) {
  if (!step) return "—";
  if (step.ms < 1000) return `${step.ms} ms`;
  return `${(step.ms / 1000).toFixed(3)} s`;
}

export function shortKind(kind) {
  return String(kind || "").replace(/^omr\.(directory|file)\./, "");
}

/**
 * Virtualized event-log window around follow-latest or scrub cursor.
 * @returns {{ start: number, visible: number, slice: object[], padTop: number, padBottom: number, total: number }}
 */
export function computeEventLogWindow(
  eventsUpTo,
  { cursorSeq, followLatest, playing, viewH = 220, rowH = 22 } = {},
) {
  const visible = Math.max(8, Math.ceil(viewH / rowH) + 4);
  const all = eventsUpTo || [];
  const total = all.length;
  let start = 0;
  if (followLatest || playing) {
    start = Math.max(0, total - visible);
  } else {
    const cursorIdx = Math.max(
      0,
      all.findIndex((event) => (event.seq || 0) >= cursorSeq),
    );
    const idx = cursorIdx >= 0 ? cursorIdx : total - 1;
    start = Math.max(
      0,
      Math.min(total - visible, idx - Math.floor(visible / 2)),
    );
  }
  const slice = all.slice(start, start + visible);
  const padTop = start * rowH;
  const padBottom = Math.max(0, (total - start - slice.length) * rowH);
  return { start, visible, slice, padTop, padBottom, total, rowH };
}

export function eventLogMetaText(cursorSeq, window) {
  const { total, start, slice } = window;
  return total
    ? `seq ≤ ${cursorSeq} · showing ${start + 1}–${start + slice.length} / ${total}`
    : "no events";
}

/** Inner HTML for one event-log row (caller sets className / onclick). */
export function eventLogRowInnerHtml(event) {
  const kind = String(event.kind || "");
  const sheet = event.sheet_id ? String(event.sheet_id) : "—";
  return (
    `<span class="seq">${event.seq ?? "?"}</span>` +
    `<span class="status">${event.status || ""}</span>` +
    `<span class="kind">${kind}</span>` +
    `<span class="sheet">${sheet}</span>` +
    `<span class="anim-dot" title=""></span>`
  );
}

export function eventLogRowClassName(event, cursorSeq, animIdle) {
  const isCurrent = (event.seq || 0) === cursorSeq;
  return (
    "event-log-row" +
    (isCurrent ? " current" : "") +
    (isCurrent && animIdle ? " anim-idle" : "")
  );
}

export function eventLogRowTitle(event) {
  return `${event.kind || ""} · ${event.sheet_id || ""} · seq ${event.seq ?? "?"}`;
}

export function eventLogAnimDotTitle(event, cursorSeq, animIdle) {
  const isCurrent = (event.seq || 0) === cursorSeq;
  if (isCurrent && animIdle) return "anim idle";
  if (isCurrent) return "anim settling";
  return "";
}
