/**
 * PassWave Gantt — derive bars from finished field/reduce leaves.
 * Mirrors Python `_phase_for_event` / PassPlan phases (detect→reduce→interpret|produce).
 * No extra NDJSON kinds required; OCR/barcode use produce-only bars.
 */

const PHASE_ORDER = Object.freeze([
  "detect",
  "produce",
  "reduce",
  "interpret",
  "analytics",
]);

const PHASE_COLORS = Object.freeze({
  detect: "#1d4e89",
  reduce: "#0f766e",
  interpret: "#166534",
  produce: "#854d0e",
  analytics: "#6b21a8",
});

function fieldIdOf(event) {
  const attrs = event?.attrs;
  if (attrs && typeof attrs === "object" && attrs.field_id != null) {
    return String(attrs.field_id);
  }
  return event?.field_id ? String(event.field_id) : "";
}

/** Same buckets as Python ``_phase_for_event`` (finished leaves only). */
export function phaseForEvent(event) {
  if (!event || event.status === "started") return null;
  const kind = String(event.kind || "");
  const fieldId = fieldIdOf(event);
  if (kind.startsWith("omr.file.detection.") && fieldId) return "detect";
  if (
    kind === "omr.file.interpretation.bubbles_threshold.threshold_calculation"
  ) {
    return "reduce";
  }
  if (
    kind.startsWith("omr.file.interpretation.") &&
    kind !==
      "omr.file.interpretation.bubbles_threshold.threshold_calculation" &&
    fieldId
  ) {
    const attrs = event.attrs || {};
    if (attrs.phase === "produce") return "produce";
    return "interpret";
  }
  return null;
}

/**
 * @param {object[]} eventsUpTo
 * @param {{ sheetId?: string|null, maxBars?: number }} [options]
 * @returns {{ bars: object[], maxDuration: number, reduceFinished: boolean }}
 */
export function collectPassWaveBars(
  eventsUpTo,
  { sheetId = null, maxBars = 48 } = {},
) {
  const bars = [];
  let reduceFinished = false;
  for (const event of eventsUpTo || []) {
    if (sheetId && event.sheet_id && event.sheet_id !== sheetId) continue;
    const phase = phaseForEvent(event);
    if (!phase) continue;
    if (phase === "reduce") {
      reduceFinished = true;
    }
    const duration = Number(event.duration_s) || 0;
    bars.push({
      fieldId: fieldIdOf(event) || "(file)",
      phase,
      barrier: phase === "reduce",
      durationS: duration,
      seq: event.seq || 0,
      kind: event.kind || "",
      color: PHASE_COLORS[phase] || "#64748b",
    });
  }
  bars.sort((a, b) => a.seq - b.seq);
  const capped = bars.length > maxBars ? bars.slice(-maxBars) : bars;
  let maxDuration = 0;
  for (const bar of capped) {
    if (bar.durationS > maxDuration) maxDuration = bar.durationS;
  }
  return {
    bars: capped,
    maxDuration: maxDuration || 0.001,
    reduceFinished,
    phaseOrder: PHASE_ORDER,
  };
}

/** Compact HTML strip for the interpret / detect faceplate. */
export function renderPassWaveGanttHtml(board) {
  if (!board || !board.bars.length) {
    return '<div class="hist"><div class="hist-title">pass waves · no field ops yet</div></div>';
  }
  const rows = board.bars
    .map((bar) => {
      const pct = Math.max(
        4,
        Math.round((bar.durationS / board.maxDuration) * 100),
      );
      const label = `${bar.fieldId} · ${bar.phase}${bar.barrier ? " ⟂" : ""}`;
      return (
        `<div class="pass-wave-row" title="${label} · ${bar.durationS.toFixed(3)}s">` +
        `<span class="pass-wave-label">${label}</span>` +
        `<span class="pass-wave-bar" style="width:${pct}%;background:${bar.color}"></span>` +
        `<span class="pass-wave-dur">${bar.durationS.toFixed(2)}s</span>` +
        `</div>`
      );
    })
    .join("");
  const reduceNote = board.reduceFinished ? " · reduce barrier crossed" : "";
  return (
    `<div class="hist pass-wave-gantt">` +
    `<div class="hist-title">pass waves · PassPlan${reduceNote}</div>` +
    `<div class="pass-wave-rows">${rows}</div>` +
    `</div>`
  );
}
