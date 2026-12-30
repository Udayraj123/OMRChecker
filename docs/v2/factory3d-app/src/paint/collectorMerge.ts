/**
 * Collector wall: what each kind bay handed to the merge for one sheet.
 */
import { trackMeta } from "../domain/kindTracks.ts";
import { NEXT_TRACK_AFTER, trackForKind } from "../domain/plantBays.ts";

import type { FactoryEvent } from "../types/index.ts";
import type { PlotRect } from "./detectBayPaint.ts";

const INTERPRETATION_PREFIX = "omr.file.interpretation.";

interface MergeRow {
  track: string;
  label: string;
  fields: number;
  meanConfidence: number | null;
}

interface MergeAnswer {
  fieldId: string;
  text: string;
}

export interface MergeSummary {
  rows: MergeRow[];
  answers: MergeAnswer[];
  totalFields: number;
}

/** `kindTracks` are the kind bays in use; a null `sheetId` summarizes any sheet. */
export function collectMergeSummary(
  events: readonly FactoryEvent[] | null | undefined,
  kindTracks: readonly string[],
  sheetId: string | null,
  cursorSeq: number,
): MergeSummary {
  // A bay with a follow-up bay hands over there, so only final bays merge.
  const rows = kindTracks
    .filter((track) => !NEXT_TRACK_AFTER[track])
    .map((track) => ({
      track,
      label: trackMeta(track)?.label || track,
      fields: 0,
      confidenceSum: 0,
      confidenceCount: 0,
    }));
  const byTrack = new Map(rows.map((row) => [row.track, row]));
  const answers: MergeAnswer[] = [];
  for (const event of events || []) {
    if ((event.seq || 0) > cursorSeq) break;
    if (event.status !== "finished" || !event.field_id) continue;
    if (sheetId && event.sheet_id !== sheetId) continue;
    const kind = String(event.kind || "");
    if (!kind.startsWith(INTERPRETATION_PREFIX)) continue;
    const row = byTrack.get(trackForKind(kind) ?? "");
    if (!row) continue;
    const attrs = event.attrs || {};
    row.fields += 1;
    if (typeof attrs.confidence === "number") {
      row.confidenceSum += attrs.confidence;
      row.confidenceCount += 1;
    }
    if (attrs.value != null && String(attrs.value) !== "") {
      answers.push({ fieldId: event.field_id, text: String(attrs.value) });
    }
  }
  return {
    rows: rows.map(({ confidenceSum, confidenceCount, ...row }) => ({
      ...row,
      meanConfidence: confidenceCount ? confidenceSum / confidenceCount : null,
    })),
    answers,
    totalFields: rows.reduce((sum, row) => sum + row.fields, 0),
  };
}

/** Paint the merge summary: one row per kind bay, then the latest answers. */
export function paintCollectorMerge(
  ctx: CanvasRenderingContext2D,
  plot: Pick<PlotRect, "left" | "top">,
  summary: MergeSummary,
  sheetLabel: string | null | undefined,
): void {
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 13px sans-serif";
  ctx.fillText(
    `collector · merged fields${sheetLabel ? ` · ${sheetLabel}` : ""}`,
    plot.left,
    plot.top + 2,
  );
  if (!summary.totalFields) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.fillText(
      "waiting for kind bays to hand over fields…",
      plot.left,
      plot.top + 30,
    );
    return;
  }
  let y = plot.top + 28;
  ctx.font = "12px sans-serif";
  for (const row of summary.rows) {
    const confidence = row.meanConfidence == null ? "–" : row.meanConfidence.toFixed(2);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(row.label, plot.left, y);
    ctx.fillText(`${row.fields} fields`, plot.left + 90, y);
    ctx.fillText(`conf ${confidence}`, plot.left + 190, y);
    y += 20;
  }
  y += 8;
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("latest answers", plot.left, y);
  y += 18;
  ctx.fillStyle = "#e2e8f0";
  const latest = summary.answers.slice(-6);
  for (const answer of latest) {
    ctx.fillText(`${answer.fieldId.slice(0, 22)}  →  ${answer.text}`, plot.left, y);
    y += 16;
  }
}
