/**
 * Detect / collector wall canvas paints: mean-intensity, fill%, histograms,
 * gap annotations, and strategy dispatch.
 */

import { clamp } from "../domain/plantTiming.ts";
import {
  BARCODE_BAY,
  BUBBLES_DETECT_BAY,
  OCR_BAY,
  trackForKind,
} from "../domain/plantBays.ts";
import type { AnimLedger } from "../domain/animClock.ts";
import type {
  ActivityCut,
  ActivityLayer,
  ActivitySignal,
} from "../domain/bayActivity.ts";
import type { FactoryEvent } from "../types/index.ts";

export interface PlotRect {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

interface FieldCellBox {
  left: number;
  top: number;
  cellW: number;
  cellH: number;
  cell: PlotRect;
}

interface WallBar {
  value: number;
  label?: string | null;
  name?: string | null;
  confidence?: number | null;
}

interface FieldGroup {
  field: string;
  signals: ActivitySignal[];
  maxSeq: number;
  confidence?: number | null;
  splitMean?: number | null;
  maxJump?: number | null;
}

interface MeanGap {
  afterIndex: number;
  gap: number;
  split: number;
}

interface SheetConfidenceSummary {
  fieldCount: number;
  meanField: number | null;
  sheetConfidence: number | null;
  lowBelow: number | null;
}

/** Panel state the threshold swipe reads and writes. */
export interface ThresholdPanel {
  anim: AnimLedger;
  thrSwipeKey: string;
}

interface DetectPaintOptions {
  allEvents?: readonly FactoryEvent[] | null;
  activeKindTracks?: readonly string[] | null;
  fieldPlotSlots: number;
  defaultLowConfidenceBelow: number;
}

export interface StrategyPaintOptions extends DetectPaintOptions {
  buckets: number;
  binSize: number;
  panel?: ThresholdPanel | null;
  eventsUpTo?: readonly FactoryEvent[] | null;
}

interface BarPaintOptions<B extends WallBar> {
  labelBars?: boolean;
  yMin?: number | null;
  yMax?: number | null;
  colorForBar?: ((bar: B, unit: number) => string) | null;
}

interface TrackProgressStyle {
  color: string;
  unitHint: string;
}

interface ProgressBarRect {
  left: number;
  right: number;
  top: number;
  height: number;
}

function layerSheetConfidence(layer: { cuts: readonly ActivityCut[] }): number | null {
  const cut = [...layer.cuts].reverse().find((c) => c.label === "sheet_confidence");
  return cut ? cut.value : null;
}

function sheetConfidenceSummary(
  eventsUpTo: readonly FactoryEvent[],
  sheetId: string | null | undefined,
): SheetConfidenceSummary {
  const fieldScores: number[] = [];
  let sheetConfidence: number | null = null;
  let lowBelow: number | null = null;
  for (const event of eventsUpTo) {
    if (event.sheet_id !== sheetId || event.status !== "finished") continue;
    const attrs = event.attrs || {};
    const kind = event.kind || "";
    if (
      kind.startsWith("omr.file.detection.bubbles_threshold") &&
      attrs.confidence != null
    ) {
      fieldScores.push(Number(attrs.confidence));
    }
    if (kind.includes("threshold_calculation")) {
      if (attrs.sheet_confidence != null)
        sheetConfidence = Number(attrs.sheet_confidence);
      if (attrs.low_confidence_below != null)
        lowBelow = Number(attrs.low_confidence_below);
    }
  }
  return {
    fieldCount: fieldScores.length,
    meanField: fieldScores.length
      ? fieldScores.reduce((a, b) => a + b, 0) / fieldScores.length
      : null,
    sheetConfidence,
    lowBelow,
  };
}

function mapSignalsToBars(signals: readonly WallBar[], binSize: number): WallBar[] {
  if (binSize <= 1) {
    return signals.map((signal) => ({
      value: signal.value,
      label: signal.label || null,
      name: signal.name || null,
      confidence: signal.confidence,
    }));
  }
  const bars: WallBar[] = [];
  for (let i = 0; i < signals.length; i += binSize) {
    const chunk = signals.slice(i, i + binSize);
    const fields = [...new Set(chunk.map((s) => s.label).filter(Boolean))];
    bars.push({
      value: chunk.reduce((sum, signal) => sum + signal.value, 0) / chunk.length,
      label: fields.length === 1 ? fields[0] : fields[0] ? `${fields[0]}+` : null,
      name: chunk.length === 1 ? chunk[0]!.name : null,
      confidence: chunk.find((s) => typeof s.confidence === "number")?.confidence,
    });
  }
  return bars;
}

/** Mean / gap walls: sort by value (unmarked→marked). */
function binSortedSignals(signals: readonly WallBar[], binSize: number): WallBar[] {
  const sorted = signals.slice().sort((a, b) => a.value - b.value);
  return mapSignalsToBars(sorted, binSize);
}

/** Fill% wall: keep bubble order as emitted (no percentage sort). */
function binEmitOrderSignals(signals: readonly WallBar[], binSize: number): WallBar[] {
  return mapSignalsToBars(signals.slice(), binSize);
}

function fieldColor(label: string | null | undefined, fallback: string): string {
  if (!label) return fallback;
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash = (hash * 31 + label.charCodeAt(i)) | 0;
  }
  const hue = Math.abs(hash) % 360;
  return `hsl(${hue} 58% 58%)`;
}

function valueAxisY(plot: PlotRect, yMin: number, yMax: number, value: number): number {
  if (yMax <= yMin) return plot.bottom;
  const unit = clamp((value - yMin) / (yMax - yMin), 0, 1);
  return plot.bottom - unit * (plot.bottom - plot.top);
}

function paintValueAxisLine(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  yMin: number,
  yMax: number,
  value: number,
  color: string,
  dash: "solid" | "dashed" | "dotted",
  label: string,
  labelX: number,
): void {
  const y = valueAxisY(plot, yMin, yMax, value);
  ctx.strokeStyle = color;
  ctx.lineWidth = dash === "solid" ? 2.5 : 2;
  ctx.setLineDash(dash === "dotted" ? [2, 4] : [7, 5]);
  ctx.beginPath();
  ctx.moveTo(plot.left, y);
  ctx.lineTo(plot.right, y);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = color;
  ctx.font = "10px sans-serif";
  ctx.fillText(label, labelX, Math.max(plot.top + 11, y - 3));
}

function easeOutCubic(t: number): number {
  return 1 - (1 - t) ** 3;
}

/** Sword-like slash that settles into the threshold cut line. */
function paintThresholdSword(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  y: number,
  progress: number,
  color: string,
  label: string,
  labelX: number,
): void {
  const grow = easeOutCubic(clamp(progress, 0, 1));
  const x0 = plot.left;
  const x1 = plot.right;
  const tipX = x0 + (x1 - x0) * grow;
  const tilt = 14 * (1 - grow * 0.85);
  ctx.save();
  // Trail / afterimage.
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.22 + (1 - grow) * 0.35;
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y - tilt);
  ctx.lineTo(tipX, y + tilt * 0.2);
  ctx.stroke();
  // Blade edge.
  ctx.globalAlpha = 0.95;
  ctx.lineWidth = 2.8;
  ctx.shadowColor = color;
  ctx.shadowBlur = 10 * (1 - grow);
  ctx.beginPath();
  ctx.moveTo(x0, y - tilt * 0.55);
  ctx.lineTo(tipX, y + tilt * 0.12);
  ctx.stroke();
  // Tip spark while in flight.
  if (grow < 0.98) {
    ctx.shadowBlur = 0;
    ctx.fillStyle = "#f8fafc";
    ctx.globalAlpha = 0.85 * (1 - grow);
    ctx.beginPath();
    ctx.arc(tipX, y, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  // Settled dashed residue under the blade as it finishes.
  if (grow > 0.35) {
    ctx.save();
    ctx.globalAlpha = clamp((grow - 0.35) / 0.65, 0, 1);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(tipX, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.font = "10px sans-serif";
    ctx.fillText(label, labelX, Math.max(plot.top + 11, y - 3));
    ctx.restore();
  }
}

/**
 * Progressive detect walls accumulate every sheet's bubbles under the same
 * field label. Keep one row per bubble name (latest seq) so x-axis labels
 * stay A–D / 0–9 instead of ABCDABCD when multiple sheets have finished.
 */
function dedupeFieldSignalsByBubble(
  signals: readonly ActivitySignal[],
): ActivitySignal[] {
  const byKey = new Map<string, ActivitySignal>();
  let anon = 0;
  for (const signal of signals || []) {
    const key =
      signal.name != null && String(signal.name)
        ? String(signal.name)
        : `anon:${anon++}`;
    const existing = byKey.get(key);
    if (!existing || (signal.seq || 0) >= (existing.seq || 0)) {
      byKey.set(key, signal);
    }
  }
  return [...byKey.values()];
}

function groupSignalsByField(signals: readonly ActivitySignal[]): FieldGroup[] {
  const groups = new Map<string, ActivitySignal[]>();
  for (const signal of signals) {
    const key = signal.label || "field";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(signal);
  }
  // Most recently updated fields last (for the visible slot window).
  return [...groups.entries()]
    .map(([field, items]) => {
      const deduped = dedupeFieldSignalsByBubble(items);
      return {
        field,
        signals: deduped,
        maxSeq: deduped.reduce((m, s) => Math.max(m, s.seq || 0), 0),
        confidence: deduped.find((s) => typeof s.confidence === "number")?.confidence,
        // Detect-time gap midpoint (confidence), not interpret local_threshold.
        splitMean: deduped.find((s) => typeof s.confidenceSplitMean === "number")
          ?.confidenceSplitMean,
        // Largest adjacent mean jump (gap size) from detect attrs.
        maxJump: deduped.find((s) => typeof s.confidenceMaxJump === "number")
          ?.confidenceMaxJump,
      };
    })
    .sort((a, b) => a.maxSeq - b.maxSeq);
}

/**
 * Largest gap between sorted mean bars — used for thinkcell-style annotation
 * (height = jump) and, on interpret only, the old split midpoint.
 */
function largestMeanGap(
  bars: readonly { value: number }[] | null | undefined,
): MeanGap | null {
  if (!bars || bars.length < 2) return null;
  let afterIndex = 0;
  let gap = -1;
  for (let i = 0; i < bars.length - 1; i += 1) {
    const jump = Number(bars[i + 1]!.value) - Number(bars[i]!.value);
    if (jump > gap) {
      gap = jump;
      afterIndex = i;
    }
  }
  if (gap < 0) return null;
  return {
    afterIndex,
    gap,
    split: (Number(bars[afterIndex]!.value) + Number(bars[afterIndex + 1]!.value)) / 2,
  };
}

/**
 * Thinkcell-style gap annotation: vertical tick whose height equals the mean
 * jump, anchored on the previous (lower) bar top — not a full-plot divider.
 */
function paintGapBarAnnotation(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  bars: readonly WallBar[],
  gapInfo: MeanGap | null,
  labelGap: number | null | undefined,
  yMin: number,
  yMax: number,
): void {
  if (!gapInfo || !bars.length || yMax <= yMin) return;
  const prev = bars[gapInfo.afterIndex];
  const next = bars[gapInfo.afterIndex + 1];
  if (!prev || !next) return;
  const barW = (plot.right - plot.left) / bars.length;
  const xMid = plot.left + (gapInfo.afterIndex + 1) * barW;
  const yPrev = valueAxisY(plot, yMin, yMax, Number(prev.value));
  const yNext = valueAxisY(plot, yMin, yMax, Number(next.value));
  const yLo = Math.min(yPrev, yNext);
  const yHi = Math.max(yPrev, yNext);
  if (yHi - yLo < 2) return;
  ctx.save();
  ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
  ctx.fillStyle = "rgba(251, 191, 36, 0.95)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  // Cap on previous bar top, stem up to next bar top, small end caps.
  ctx.moveTo(xMid - 4, yPrev);
  ctx.lineTo(xMid + 4, yPrev);
  ctx.moveTo(xMid, yPrev);
  ctx.lineTo(xMid, yNext);
  ctx.moveTo(xMid - 4, yNext);
  ctx.lineTo(xMid + 4, yNext);
  ctx.stroke();
  ctx.font = "9px sans-serif";
  const label = `gap=${Number(labelGap ?? gapInfo.gap).toFixed(1)}`;
  const labelX = Math.min(xMid + 5, plot.right - 40);
  const labelY = Math.max(plot.top + 10, (yLo + yHi) / 2 + 3);
  ctx.fillText(label, labelX, labelY);
  ctx.restore();
}

/** Keep full-height gap line for interpret faceplate until local exists. */
function paintVerticalGapLine(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  bars: readonly { value: number }[],
  gapInfo: MeanGap | null,
  labelGap: number | null | undefined,
): void {
  if (!gapInfo || !bars.length) return;
  const barW = (plot.right - plot.left) / bars.length;
  const x = plot.left + (gapInfo.afterIndex + 1) * barW;
  ctx.save();
  ctx.strokeStyle = "rgba(251, 191, 36, 0.95)";
  ctx.lineWidth = 2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(x, plot.top + 2);
  ctx.lineTo(x, plot.bottom - 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(251, 191, 36, 0.95)";
  ctx.font = "9px sans-serif";
  const label = `gap=${Number(labelGap ?? gapInfo.gap).toFixed(1)}`;
  ctx.fillText(label, Math.min(x + 3, plot.right - 42), plot.top + 10);
  ctx.restore();
}

/**
 * Detect wall queue: incomplete fields (no confidence yet) as a vertical
 * list; full fields vanish except the live tip so the wall stays focused.
 */
function selectDetectFieldQueue(
  fieldGroups: readonly FieldGroup[],
  maxPanels: number,
): FieldGroup[] {
  const slots = Math.max(1, maxPanels || 1);
  const incomplete = fieldGroups.filter(
    (group) => typeof group.confidence !== "number",
  );
  if (incomplete.length) return incomplete.slice(-slots);
  return fieldGroups.slice(-1);
}

/**
 * Collector / interpret debug panels: top N lowest field confidence
 * (hardest mark/unmark gaps), then fill remaining slots with incomplete.
 */
function selectLowestConfidenceFieldPanels(
  fieldGroups: readonly FieldGroup[],
  maxPanels: number,
): FieldGroup[] {
  const slots = Math.max(1, maxPanels || 1);
  const withConf = fieldGroups
    .filter(
      (group): group is FieldGroup & { confidence: number } =>
        typeof group.confidence === "number",
    )
    .slice()
    .sort((a, b) => a.confidence - b.confidence);
  const incomplete = fieldGroups.filter(
    (group) => typeof group.confidence !== "number",
  );
  const picks: FieldGroup[] = withConf.slice(0, slots);
  if (picks.length < slots) {
    picks.push(...incomplete.slice(0, slots - picks.length));
  }
  return picks;
}

function detectFieldAggregateStats(fieldGroups: readonly FieldGroup[]) {
  const confs = fieldGroups
    .map((g) => g.confidence)
    .filter((c): c is number => typeof c === "number");
  const gaps = fieldGroups
    .map((g) => g.maxJump)
    .filter((g): g is number => typeof g === "number");
  const done = confs.length;
  const total = fieldGroups.length;
  const meanC = confs.length ? confs.reduce((a, b) => a + b, 0) / confs.length : null;
  const minC = confs.length ? Math.min(...confs) : null;
  const meanGap = gaps.length ? gaps.reduce((a, b) => a + b, 0) / gaps.length : null;
  return { done, total, meanC, minC, meanGap };
}

/** Unique finished detection fields for a kind track (full run or up-to). */
function countTrackDetectionFields(
  eventList: readonly FactoryEvent[] | null | undefined,
  trackId: string,
): number {
  const fields = new Set();
  for (const event of eventList || []) {
    if (event.status !== "finished") continue;
    const kind = String(event.kind || "");
    if (!kind.startsWith("omr.file.detection.")) continue;
    if (trackForKind(kind) !== trackId) continue;
    const fieldId = event.field_id || event.attrs?.field_id;
    if (fieldId) fields.add(String(fieldId));
  }
  return fields.size;
}

/**
 * Bubble / unit progress for a kind track.
 * Bubbles: sum of ``bubble_items.length`` on finished detection leaves
 * (one field emits many bubbles). OCR/barcode: one unit per finished leaf.
 */
function countTrackDetectionUnits(
  eventList: readonly FactoryEvent[] | null | undefined,
  trackId: string,
): number {
  let n = 0;
  for (const event of eventList || []) {
    if (event.status !== "finished") continue;
    const kind = String(event.kind || "");
    if (!kind.startsWith("omr.file.detection.")) continue;
    if (trackForKind(kind) !== trackId) continue;
    if (trackId === BUBBLES_DETECT_BAY) {
      const items = event.attrs?.bubble_items;
      if (Array.isArray(items) && items.length) n += items.length;
      else n += 1;
    } else {
      n += 1;
    }
  }
  return n;
}

function paintFullWidthProgressBar(
  ctx: CanvasRenderingContext2D,
  { left, right, top, height }: ProgressBarRect,
  fraction: number,
  color: string,
  label: string,
): void {
  const w = Math.max(1, right - left);
  const h = Math.max(6, height);
  const t = clamp(fraction, 0, 1);
  ctx.save();
  ctx.fillStyle = "rgba(30, 41, 59, 0.85)";
  ctx.fillRect(left, top, w, h);
  ctx.fillStyle = color || "rgba(56, 189, 248, 0.9)";
  ctx.fillRect(left, top, w * t, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
  ctx.strokeRect(left + 0.5, top + 0.5, w - 1, h - 1);
  if (label) {
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 10px sans-serif";
    ctx.fillText(label, left + 4, top + h - 3);
  }
  ctx.restore();
}

/** Full-width field + kind-track progress strips for the detect wall. */
function paintDetectProgressHeader(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  fieldGroups: readonly FieldGroup[],
  eventsUpTo: readonly FactoryEvent[],
  opts: DetectPaintOptions,
): number {
  const stats = detectFieldAggregateStats(fieldGroups);
  const totalFields = Math.max(
    stats.total,
    countTrackDetectionFields(opts.allEvents || eventsUpTo, BUBBLES_DETECT_BAY),
  );
  const fieldFrac = totalFields ? stats.done / totalFields : 0;
  let y = plot.top;
  const barH = 12;
  const gap = 3;
  // Fields = unique field_id leaves; bubbles = sum of bubble_items (≠ field count).
  paintFullWidthProgressBar(
    ctx,
    { left: plot.left, right: plot.right, top: y, height: barH },
    fieldFrac,
    "rgba(56, 189, 248, 0.92)",
    `fields ${stats.done}/${totalFields}` +
      (stats.meanC != null ? ` · mean c=${stats.meanC.toFixed(2)}` : "") +
      (stats.minC != null ? ` · min c=${stats.minC.toFixed(2)}` : "") +
      (stats.meanGap != null ? ` · mean gap=${stats.meanGap.toFixed(1)}` : ""),
  );
  y += barH + gap;
  const tracks = opts.activeKindTracks?.length
    ? opts.activeKindTracks
    : [BUBBLES_DETECT_BAY];
  for (const trackId of tracks) {
    const done = countTrackDetectionUnits(eventsUpTo, trackId);
    const total = Math.max(
      done,
      countTrackDetectionUnits(opts.allEvents || eventsUpTo, trackId),
    );
    if (!total && trackId !== BUBBLES_DETECT_BAY) continue;
    const label = trackId.replace(/^track\./, "");
    const { color, unitHint } = trackProgressStyle(trackId);
    paintFullWidthProgressBar(
      ctx,
      { left: plot.left, right: plot.right, top: y, height: barH },
      total ? done / total : 0,
      color,
      `${label} ${done}/${total || "—"} · ${unitHint}`,
    );
    y += barH + gap;
  }
  return y + 2;
}

const TRACK_PROGRESS_STYLE: Readonly<Record<string, TrackProgressStyle>> =
  Object.freeze({
    [BUBBLES_DETECT_BAY]: {
      color: "rgba(56, 189, 248, 0.75)",
      unitHint: "bubble items",
    },
    [OCR_BAY]: { color: "rgba(251, 191, 36, 0.92)", unitHint: "field leaves" },
    [BARCODE_BAY]: {
      color: "rgba(244, 114, 182, 0.92)",
      unitHint: "field leaves",
    },
  });

function trackProgressStyle(trackId: string): TrackProgressStyle {
  return TRACK_PROGRESS_STYLE[trackId] || TRACK_PROGRESS_STYLE[OCR_BAY]!;
}

function yRangeForBars(
  bars: readonly { value: number }[],
  extraValues: readonly (number | null | undefined)[] = [],
): { yMin: number; yMax: number } {
  const values = [
    ...bars.map((bar) => bar.value),
    ...extraValues.filter((v): v is number => typeof v === "number"),
  ];
  if (!values.length) return { yMin: 0, yMax: 1 };
  let yMin = Math.min(...values);
  let yMax = Math.max(...values);
  const margin = Math.max(4, (yMax - yMin) * 0.1);
  yMin = Math.floor(yMin - margin);
  yMax = Math.ceil(yMax + margin);
  if (yMax <= yMin) yMax = yMin + 1;
  return { yMin, yMax };
}

function paintBarsInPlot<B extends WallBar>(
  ctx: CanvasRenderingContext2D,
  bars: readonly B[],
  plot: PlotRect,
  color: string,
  {
    labelBars = true,
    yMin = null,
    yMax = null,
    colorForBar = null,
  }: BarPaintOptions<B> = {},
): { yMin: number; yMax: number } {
  if (!bars.length) return { yMin: 0, yMax: 1 };
  const range = yMin != null && yMax != null ? { yMin, yMax } : yRangeForBars(bars);
  ({ yMin, yMax } = range);
  const barW = (plot.right - plot.left) / bars.length;
  for (let i = 0; i < bars.length; i += 1) {
    const bar = bars[i]!;
    const unit = (bar.value - yMin) / (yMax - yMin);
    const barH = unit * (plot.bottom - plot.top);
    const x = plot.left + i * barW + (bars.length > 40 ? 0 : 1);
    const w = Math.max(1, barW - (bars.length > 40 ? 0 : 1));
    ctx.fillStyle = colorForBar ? colorForBar(bar, unit) : color;
    ctx.globalAlpha = 0.55 + unit * 0.4;
    ctx.fillRect(x, plot.bottom - barH, w, barH);
    ctx.globalAlpha = 1;
    if (labelBars && bar.name && w >= 7) {
      const text = String(bar.name).includes("_")
        ? String(bar.name).split("_").pop()!
        : String(bar.name);
      // Skip repeat labels (same bubble letter twice in a row after sort).
      const prev = i > 0 ? bars[i - 1] : null;
      const prevText =
        prev && prev.name
          ? String(prev.name).includes("_")
            ? String(prev.name).split("_").pop()
            : String(prev.name)
          : null;
      if (prevText === text) continue;
      ctx.save();
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "8px sans-serif";
      ctx.translate(x + w * 0.55, plot.bottom - 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText(text, 0, 0);
      ctx.restore();
    }
  }
  return { yMin, yMax };
}

/** Tint: high field confidence → amber fill; low → muted slate. */
function fillPctBarColor(bar: WallBar, _unit: number, fallback: string): string {
  const conf = typeof bar.confidence === "number" ? bar.confidence : null;
  if (conf == null) return fallback || "#f59e0b";
  const t = Math.max(0, Math.min(1, conf));
  const r = Math.round(100 + (245 - 100) * t);
  const g = Math.round(116 + (158 - 116) * t);
  const b = Math.round(134 + (11 - 134) * t);
  return `rgb(${r},${g},${b})`;
}

/**
 * Mean bars: high field confidence (c) → bright sky; low → muted slate.
 * c = GapSeparationConfidenceScorer field clarity (0–1), not fill%.
 */
function confidenceMeanBarColor(bar: WallBar, _unit: number, fallback: string): string {
  const conf = typeof bar.confidence === "number" ? bar.confidence : null;
  if (conf == null) return fallback || "#38bdf8";
  const t = Math.max(0, Math.min(1, conf));
  const r = Math.round(71 + (56 - 71) * t);
  const g = Math.round(85 + (189 - 85) * t);
  const b = Math.round(105 + (248 - 105) * t);
  return `rgb(${r},${g},${b})`;
}

/**
 * Per-field local_threshold_for_field from interpretation leaves
 * (Python ``plot_field_local_threshold`` green line).
 */
function localThresholdByField(
  eventsUpTo: readonly FactoryEvent[] | null | undefined,
): Map<string, number> {
  const byField = new Map<string, number>();
  for (const event of eventsUpTo || []) {
    if (event.status !== "finished") continue;
    const kind = String(event.kind || "");
    if (!kind.startsWith("omr.file.interpretation.bubbles_threshold")) continue;
    if (kind.includes("threshold_calculation")) continue;
    const attrs = event.attrs || {};
    const local = attrs.local_threshold_for_field;
    if (typeof local !== "number") continue;
    const fieldId = event.field_id || attrs.field_id;
    if (!fieldId) continue;
    byField.set(String(fieldId), Number(local));
  }
  return byField;
}

function paintDetectMeanFieldPanel(
  ctx: CanvasRenderingContext2D,
  group: FieldGroup,
  cellBox: FieldCellBox,
  layer: ActivityLayer,
  binSize: number,
  opts: DetectPaintOptions,
): void {
  const { left, top, cellW, cellH, cell } = cellBox;
  const lowBelow =
    typeof layer.lowConfidenceBelow === "number"
      ? layer.lowConfidenceBelow
      : opts.defaultLowConfidenceBelow;
  const low = typeof group.confidence === "number" && group.confidence < lowBelow;
  if (low) {
    ctx.fillStyle = "rgba(185, 28, 28, 0.14)";
    ctx.fillRect(left + 0.5, top + 0.5, cellW - 1, cellH - 1);
  }
  ctx.strokeStyle = low ? "rgba(248, 113, 113, 0.55)" : "rgba(148, 163, 184, 0.35)";
  ctx.strokeRect(left + 0.5, top + 0.5, cellW - 1, cellH - 1);
  const confBit =
    typeof group.confidence === "number"
      ? ` · c=${group.confidence.toFixed(2)}`
      : " · c=…";
  const gapLabel = typeof group.maxJump === "number" ? group.maxJump : null;
  const gapBit = gapLabel != null ? ` · gap=${gapLabel.toFixed(1)}` : "";
  ctx.fillStyle = low ? "#fca5a5" : "#e2e8f0";
  ctx.font = "600 10px sans-serif";
  ctx.fillText(`${group.field}${confBit}${gapBit}`, left + 4, top + 11);
  const bars = binSortedSignals(group.signals, binSize).map((bar) => ({
    ...bar,
    confidence: bar.confidence ?? group.confidence,
  }));
  const gapInfo = largestMeanGap(bars);
  const { yMin, yMax } = yRangeForBars(bars);
  const baseColor = fieldColor(group.field, layer.color);
  paintBarsInPlot(ctx, bars, cell, baseColor, {
    labelBars: bars.length <= 12,
    yMin,
    yMax,
    colorForBar: (bar, unit) => confidenceMeanBarColor(bar, unit, baseColor),
  });
  if (gapInfo) {
    paintGapBarAnnotation(
      ctx,
      cell,
      bars,
      gapInfo,
      gapLabel ?? gapInfo.gap,
      yMin,
      yMax,
    );
  }
}

function paintMeanIntensityBarplot(
  ctx: CanvasRenderingContext2D,
  layer: ActivityLayer,
  plot: PlotRect,
  binSize: number,
  panel: ThresholdPanel | null | undefined,
  eventsUpTo: readonly FactoryEvent[],
  opts: DetectPaintOptions,
): void {
  // Detect: per-field means + gap annotation (no split/n); vertical incomplete
  //   queue; full-width field/track progress. thr/local stay on interpret.
  // Interpret: local (green) + file fallback (gray); split until local exists.
  const isDetectWall = layer.strategyId === "bubbles_detection";
  const sheetConf = layerSheetConfidence(layer);
  const lowBelow =
    typeof layer.lowConfidenceBelow === "number"
      ? layer.lowConfidenceBelow
      : opts.defaultLowConfidenceBelow;
  const thr = [...layer.cuts].reverse().find((cut) => cut.label === "thr");
  const thr2 = [...layer.cuts].reverse().find((cut) => cut.label === "thr2");
  const localByField = localThresholdByField(eventsUpTo);
  const fieldGroups = groupSignalsByField(layer.signals);
  if (!fieldGroups.length) return;

  if (isDetectWall) {
    if (sheetConf != null && sheetConf < lowBelow) {
      ctx.fillStyle = "rgba(185, 28, 28, 0.18)";
      ctx.fillRect(plot.left, plot.top, plot.right - plot.left, plot.bottom - plot.top);
    }
    const queueTop = paintDetectProgressHeader(
      ctx,
      plot,
      fieldGroups,
      eventsUpTo,
      opts,
    );
    const slots = opts.fieldPlotSlots;
    const visible = selectDetectFieldQueue(fieldGroups, slots);
    const gap = 5;
    const panelH = Math.max(
      56,
      (plot.bottom - queueTop - 14 - gap * Math.max(0, visible.length - 1)) /
        Math.max(1, visible.length),
    );
    visible.forEach((group, index) => {
      const top = queueTop + index * (panelH + gap);
      const left = plot.left;
      const cellW = plot.right - plot.left;
      const cellH = panelH;
      const cell = {
        left: left + 2,
        right: left + cellW - 2,
        top: top + 14,
        bottom: top + cellH - 4,
      };
      paintDetectMeanFieldPanel(
        ctx,
        group,
        { left, top, cellW, cellH, cell },
        layer,
        binSize,
        opts,
      );
    });
    ctx.fillStyle = "#94a3b8";
    ctx.font = "9px sans-serif";
    ctx.fillText(
      "c = field confidence (gap clarity 0–1) · gap = max adjacent mean jump · thr/local at interpret",
      plot.left,
      plot.bottom + 12,
    );
    const incomplete = fieldGroups.filter(
      (g) => typeof g.confidence !== "number",
    ).length;
    if (incomplete > visible.length) {
      ctx.fillText(
        `queue ${visible.length}/${incomplete} incomplete · ${fieldGroups.length} fields seen`,
        plot.left,
        plot.bottom + 24,
      );
    }
    return;
  }

  const slots = opts.fieldPlotSlots;
  // Collector/interpret: lowest-confidence fields (debug), not latest-by-seq.
  const visible = selectLowestConfidenceFieldPanels(fieldGroups, slots);
  const hidden = Math.max(0, fieldGroups.length - visible.length);
  const hasSheetStrip = thr !== undefined;
  const sheetH = hasSheetStrip ? Math.min(78, (plot.bottom - plot.top) * 0.28) : 0;
  const gap = 6;
  const gridTop = plot.top + (hasSheetStrip ? sheetH + gap : 0);
  const cols = visible.length <= 2 ? visible.length : visible.length <= 4 ? 2 : 3;
  const rows = Math.max(1, Math.ceil(visible.length / cols));
  const cellW = (plot.right - plot.left - gap * (cols - 1)) / cols;
  const cellH = (plot.bottom - gridTop - gap * (rows - 1)) / rows;

  if (sheetConf != null && sheetConf < lowBelow) {
    ctx.fillStyle = "rgba(185, 28, 28, 0.18)";
    ctx.fillRect(plot.left, plot.top, plot.right - plot.left, plot.bottom - plot.top);
  }

  // Sheet-level strip (global threshold) once reduce emits thr.
  if (hasSheetStrip) {
    const sheetPlot = {
      left: plot.left,
      right: plot.right,
      top: plot.top + 14,
      bottom: plot.top + sheetH,
    };
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 11px sans-serif";
    const sheetBits = [
      "sheet · global",
      `fields=${fieldGroups.length}`,
      sheetConf != null ? `sheet=${sheetConf.toFixed(2)}` : null,
      localByField.size ? `local×${localByField.size}` : null,
    ].filter(Boolean);
    ctx.fillText(sheetBits.join(" · "), plot.left, plot.top + 11);
    const sheetBars = binSortedSignals(layer.signals, binSize);
    const { yMin, yMax } = yRangeForBars(sheetBars, [thr?.value, thr2?.value]);
    paintBarsInPlot(ctx, sheetBars, sheetPlot, layer.color, {
      labelBars: false,
      yMin,
      yMax,
    });
    const thrKey = `${thr.seq}:${Number(thr.value).toFixed(2)}:${thr2 ? Number(thr2.value).toFixed(2) : ""}`;
    if (panel) panel.thrSwipeKey = thrKey;
    const thrY = valueAxisY(sheetPlot, yMin, yMax, thr.value);
    const thrAge = panel ? panel.anim.progress("globalThreshold", thrKey) : 1;
    if (thrAge < 1) {
      paintThresholdSword(
        ctx,
        sheetPlot,
        thrY,
        thrAge,
        "rgba(34, 197, 94, 0.98)",
        `thr=${thr.value.toFixed(0)}`,
        sheetPlot.left + 4,
      );
    } else {
      paintValueAxisLine(
        ctx,
        sheetPlot,
        yMin,
        yMax,
        thr.value,
        "rgba(34, 197, 94, 0.95)",
        "dashed",
        `thr=${thr.value.toFixed(0)}`,
        sheetPlot.left + 4,
      );
    }
    if (thr2) {
      const thr2Y = valueAxisY(sheetPlot, yMin, yMax, thr2.value);
      const thr2Age = panel ? panel.anim.progress("secondThreshold", thrKey) : 1;
      if (thr2Age < 1 && thr2Age > 0) {
        paintThresholdSword(
          ctx,
          sheetPlot,
          thr2Y,
          thr2Age,
          "rgba(248, 113, 113, 0.98)",
          `thr2=${thr2.value.toFixed(0)}`,
          sheetPlot.left + 78,
        );
      } else if (thr2Age >= 1) {
        paintValueAxisLine(
          ctx,
          sheetPlot,
          yMin,
          yMax,
          thr2.value,
          "rgba(248, 113, 113, 0.95)",
          "dotted",
          `thr2=${thr2.value.toFixed(0)}`,
          sheetPlot.left + 78,
        );
      }
    }
  } else if (panel) {
    panel.thrSwipeKey = "";
  }

  visible.forEach((group, index) => {
    const col = index % cols;
    const row = Math.floor(index / cols);
    const left = plot.left + col * (cellW + gap);
    const top = gridTop + row * (cellH + gap);
    const cell = {
      left: left + 2,
      right: left + cellW - 2,
      top: top + 14,
      bottom: top + cellH - 4,
    };
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.strokeRect(left + 0.5, top + 0.5, cellW - 1, cellH - 1);
    const confBit =
      typeof group.confidence === "number" ? ` · c=${group.confidence.toFixed(2)}` : "";
    const bars = binSortedSignals(group.signals, binSize);
    const localThr = localByField.has(group.field)
      ? localByField.get(group.field)
      : null;
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 10px sans-serif";
    ctx.fillText(`${group.field}${confBit}`, left + 4, top + 11);
    const extras = [thr?.value, thr2?.value, group.splitMean, localThr];
    const { yMin, yMax } = yRangeForBars(bars, extras);
    paintBarsInPlot(ctx, bars, cell, fieldColor(group.field, layer.color), {
      labelBars: bars.length <= 12,
      yMin,
      yMax,
    });
    if (typeof localThr === "number") {
      if (panel) {
        const age = panel.anim.progress(
          "detectLocalThreshold",
          `local:${group.field}:${localThr.toFixed(2)}`,
        );
        const y = valueAxisY(cell, yMin, yMax, localThr);
        if (age < 1) {
          paintThresholdSword(
            ctx,
            cell,
            y,
            age,
            "rgba(34, 197, 94, 0.98)",
            `local=${localThr.toFixed(0)}`,
            cell.left + 2,
          );
        } else {
          paintValueAxisLine(
            ctx,
            cell,
            yMin,
            yMax,
            localThr,
            "rgba(34, 197, 94, 0.95)",
            "dashed",
            `local=${localThr.toFixed(0)}`,
            cell.left + 2,
          );
        }
      } else {
        paintValueAxisLine(
          ctx,
          cell,
          yMin,
          yMax,
          localThr,
          "rgba(34, 197, 94, 0.95)",
          "dashed",
          `local=${localThr.toFixed(0)}`,
          cell.left + 2,
        );
      }
    } else if (typeof group.splitMean === "number") {
      if (panel) {
        const age = panel.anim.progress(
          "detectSplitMean",
          `${group.field}:${group.maxSeq}:${group.splitMean.toFixed(2)}`,
        );
        const y = valueAxisY(cell, yMin, yMax, group.splitMean);
        if (age < 1) {
          paintThresholdSword(
            ctx,
            cell,
            y,
            age,
            "rgba(250, 204, 21, 0.95)",
            `split=${group.splitMean.toFixed(0)}`,
            cell.left + 2,
          );
        } else {
          paintValueAxisLine(
            ctx,
            cell,
            yMin,
            yMax,
            group.splitMean,
            "rgba(250, 204, 21, 0.75)",
            "dashed",
            `split=${group.splitMean.toFixed(0)}`,
            cell.left + 2,
          );
        }
      } else {
        paintValueAxisLine(
          ctx,
          cell,
          yMin,
          yMax,
          group.splitMean,
          "rgba(250, 204, 21, 0.75)",
          "dashed",
          `split=${group.splitMean.toFixed(0)}`,
          cell.left + 2,
        );
      }
    }
    if (thr) {
      paintValueAxisLine(
        ctx,
        cell,
        yMin,
        yMax,
        thr.value,
        "rgba(148, 163, 184, 0.8)",
        "dotted",
        `fallback=${Number(thr.value).toFixed(0)}`,
        cell.left + Math.max(36, (cell.right - cell.left) * 0.45),
      );
    }
  });

  ctx.fillStyle = "#94a3b8";
  ctx.font = "9px sans-serif";
  ctx.fillText(
    "interpret/collector · lowest-c fields · local (green) + fallback (gray)",
    plot.left,
    plot.bottom + 12,
  );
  if (hidden > 0 || visible.length) {
    const minShown =
      visible.length && typeof visible[visible.length - 1]!.confidence === "number"
        ? visible.reduce(
            (m, g) =>
              typeof g.confidence === "number" ? Math.min(m, g.confidence) : m,
            Number.POSITIVE_INFINITY,
          )
        : null;
    ctx.fillText(
      `showing ${visible.length}/${fieldGroups.length} lowest-c` +
        (minShown != null && Number.isFinite(minShown)
          ? ` · min c=${minShown.toFixed(2)}`
          : ""),
      plot.left,
      plot.bottom + 24,
    );
  }
}

function paintCountHistogram(
  ctx: CanvasRenderingContext2D,
  layer: ActivityLayer,
  plot: PlotRect,
  buckets: number,
): void {
  const counts = new Array<number>(buckets).fill(0);
  for (const signal of layer.signals) {
    counts[Math.floor(layer.normalize(signal.value) * buckets)]! += 1;
  }
  const maxCount = Math.max(1, ...counts);
  const barW = (plot.right - plot.left) / buckets;
  for (let i = 0; i < buckets; i += 1) {
    const barH = (counts[i]! / maxCount) * (plot.bottom - plot.top - 6);
    ctx.fillStyle = layer.color;
    ctx.globalAlpha = 0.25 + (counts[i]! / maxCount) * 0.7;
    ctx.fillRect(
      plot.left + i * barW + 2,
      plot.bottom - barH,
      Math.max(4, barW - 4),
      barH,
    );
    ctx.globalAlpha = 1;
  }
}

/** Detect fill% wall: vertical incomplete queue; bars tinted by field c. */
function paintFillPctBarplot(
  ctx: CanvasRenderingContext2D,
  layer: ActivityLayer,
  plot: PlotRect,
  binSize: number,
  eventsUpTo: readonly FactoryEvent[],
  opts: DetectPaintOptions,
): void {
  const fieldGroups = groupSignalsByField(layer.signals);
  if (!fieldGroups.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.fillText("waiting for bubble fill%…", plot.left, plot.top + 20);
    return;
  }
  const lowBelow =
    typeof layer.lowConfidenceBelow === "number"
      ? layer.lowConfidenceBelow
      : opts.defaultLowConfidenceBelow;
  const stats = detectFieldAggregateStats(fieldGroups);
  let maxFill = 0;
  for (const group of fieldGroups) {
    for (const signal of group.signals) {
      const value = Number(signal.value);
      if (Number.isFinite(value) && value > maxFill) maxFill = value;
    }
  }
  // Means layer already draws field + track progress; fill% keeps a compact
  // field bar so this band stays readable without duplicating track rows.
  const totalFields = Math.max(
    stats.total,
    countTrackDetectionFields(opts.allEvents || eventsUpTo, BUBBLES_DETECT_BAY),
  );
  const bubbleDone = countTrackDetectionUnits(eventsUpTo || [], BUBBLES_DETECT_BAY);
  const bubbleTotal = Math.max(
    bubbleDone,
    countTrackDetectionUnits(opts.allEvents || eventsUpTo, BUBBLES_DETECT_BAY),
  );
  paintFullWidthProgressBar(
    ctx,
    {
      left: plot.left,
      right: plot.right,
      top: plot.top,
      height: 12,
    },
    totalFields ? stats.done / totalFields : 0,
    "rgba(245, 158, 11, 0.92)",
    `fill fields ${stats.done}/${totalFields}` +
      (bubbleTotal ? ` · bubbles ${bubbleDone}/${bubbleTotal}` : "") +
      (stats.meanC != null ? ` · mean c=${stats.meanC.toFixed(2)}` : "") +
      (stats.minC != null ? ` · min c=${stats.minC.toFixed(2)}` : ""),
  );
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 10px sans-serif";
  ctx.fillText(
    [
      "fill% · blackness/255",
      `max=${maxFill.toFixed(2)}`,
      `low<${lowBelow.toFixed(2)}`,
      "c tints bars",
    ]
      .filter(Boolean)
      .join(" · "),
    plot.left,
    plot.top + 26,
  );
  const slots = opts.fieldPlotSlots;
  const visible = selectDetectFieldQueue(fieldGroups, slots);
  const gap = 5;
  const listTop = plot.top + 32;
  const panelH = Math.max(
    56,
    (plot.bottom - listTop - 14 - gap * Math.max(0, visible.length - 1)) /
      Math.max(1, visible.length),
  );
  visible.forEach((group, index) => {
    const top = listTop + index * (panelH + gap);
    const left = plot.left;
    const cellW = plot.right - plot.left;
    const cellH = panelH;
    const cell = {
      left: left + 2,
      right: left + cellW - 2,
      top: top + 14,
      bottom: top + cellH - 4,
    };
    const low = typeof group.confidence === "number" && group.confidence < lowBelow;
    if (low) {
      ctx.fillStyle = "rgba(185, 28, 28, 0.16)";
      ctx.fillRect(left + 0.5, top + 0.5, cellW - 1, cellH - 1);
    }
    ctx.strokeStyle = low ? "rgba(248, 113, 113, 0.55)" : "rgba(148, 163, 184, 0.35)";
    ctx.strokeRect(left + 0.5, top + 0.5, cellW - 1, cellH - 1);
    const confBit =
      typeof group.confidence === "number"
        ? ` · c=${group.confidence.toFixed(2)}`
        : " · c=…";
    ctx.fillStyle = low ? "#fca5a5" : "#e2e8f0";
    ctx.font = "600 10px sans-serif";
    ctx.fillText(`${group.field}${confBit}`, left + 4, top + 11);
    const bars = binEmitOrderSignals(group.signals, binSize).map((bar) => ({
      ...bar,
      confidence: bar.confidence ?? group.confidence,
    }));
    paintBarsInPlot(ctx, bars, cell, layer.color, {
      labelBars: bars.length <= 12,
      yMin: 0,
      yMax: 1,
      colorForBar: (bar, unit) => fillPctBarColor(bar, unit, layer.color),
    });
  });
  ctx.fillStyle = "#94a3b8";
  ctx.font = "9px sans-serif";
  ctx.fillText(
    "c = field confidence · bars in emit order (not sorted by fill%) · full fields leave the queue",
    plot.left,
    plot.bottom + 12,
  );
}

function paintEvaluateReadout(
  ctx: CanvasRenderingContext2D,
  layer: ActivityLayer,
  plot: PlotRect,
): void {
  // Compact mirror of evaluation / confidence attrs — not a second scoring UI.
  if (!layer.signals.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px sans-serif";
    ctx.fillText("waiting…", plot.left, plot.top + 22);
    return;
  }
  const signal = layer.signals[layer.signals.length - 1]!;
  const value = Number(signal.value);
  const lowBelow =
    typeof layer.lowConfidenceBelow === "number" ? layer.lowConfidenceBelow : null;
  let display;
  if (layer.strategyId === "evaluate_explanation") {
    display = value >= 0.5 ? "ready" : "missing";
  } else if (layer.normalizeMode === "confidence_0_1") {
    display = Number.isFinite(value) ? value.toFixed(2) : "—";
  } else if (layer.normalizeMode === "duration_s") {
    display = Number.isFinite(value) ? `${value.toFixed(3)}s` : "—";
  } else {
    display = Number.isFinite(value) ? String(value) : "—";
  }
  const barMax =
    layer.normalizeMode === "confidence_0_1"
      ? 1
      : Math.max(
          1,
          Math.abs(value),
          ...layer.signals.map((s) => Math.abs(Number(s.value)) || 0),
        );
  const unit = Number.isFinite(value) ? Math.min(1, Math.abs(value) / barMax) : 0;
  const barH = (plot.bottom - plot.top - 8) * unit;
  ctx.fillStyle = layer.color;
  ctx.globalAlpha = 0.35 + unit * 0.55;
  ctx.fillRect(
    plot.left,
    plot.bottom - barH,
    Math.min(56, plot.right - plot.left),
    barH,
  );
  ctx.globalAlpha = 1;
  ctx.fillStyle = "#f8fafc";
  ctx.font = "700 28px sans-serif";
  ctx.fillText(display, plot.left + 64, plot.top + 34);
  if (signal.label) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px sans-serif";
    ctx.fillText(String(signal.label), plot.left + 64, plot.top + 52);
  }
  if (lowBelow != null && layer.normalizeMode === "confidence_0_1") {
    const y = plot.bottom - (plot.bottom - plot.top - 8) * lowBelow;
    ctx.strokeStyle = "rgba(248, 113, 113, 0.85)";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(plot.left, y);
    ctx.lineTo(plot.right, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(248, 113, 113, 0.9)";
    ctx.font = "10px sans-serif";
    ctx.fillText(`low=${lowBelow.toFixed(2)}`, plot.left + 56, y - 3);
  }
}

export function paintStrategyLayer(
  ctx: CanvasRenderingContext2D,
  layer: ActivityLayer,
  plot: PlotRect,
  {
    buckets,
    binSize,
    panel,
    eventsUpTo,
    allEvents,
    activeKindTracks,
    fieldPlotSlots,
    defaultLowConfidenceBelow,
  }: StrategyPaintOptions,
): void {
  const opts = {
    allEvents,
    activeKindTracks,
    fieldPlotSlots,
    defaultLowConfidenceBelow,
  };
  if (layer.normalizeMode === "mean_0_255") {
    paintMeanIntensityBarplot(ctx, layer, plot, binSize, panel, eventsUpTo || [], opts);
    return;
  }
  if (layer.strategyId === "bubbles_fill_pct") {
    paintFillPctBarplot(ctx, layer, plot, binSize, eventsUpTo || [], opts);
    return;
  }
  if (
    layer.normalizeMode === "score_raw" ||
    layer.strategyId === "evaluate_explanation" ||
    layer.strategyId === "evaluate_sheet_confidence" ||
    layer.strategyId === "evaluate_score"
  ) {
    paintEvaluateReadout(ctx, layer, plot);
    return;
  }
  paintCountHistogram(ctx, layer, plot, buckets);
}

export {
  binSortedSignals,
  largestMeanGap,
  layerSheetConfidence,
  paintBarsInPlot,
  paintThresholdSword,
  paintValueAxisLine,
  paintVerticalGapLine,
  sheetConfidenceSummary,
  valueAxisY,
  yRangeForBars,
};
