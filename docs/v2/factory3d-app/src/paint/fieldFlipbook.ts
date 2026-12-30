/**
 * Collector-room field flipbook: page model + canvas paints.
 */

import {
  binSortedSignals,
  largestMeanGap,
  layerSheetConfidence,
  paintBarsInPlot,
  paintThresholdSword,
  paintValueAxisLine,
  paintVerticalGapLine,
  valueAxisY,
  yRangeForBars,
  type PlotRect,
  type ThresholdPanel,
} from "./detectBayPaint.ts";
import type { ActivityLayer } from "../domain/bayActivity.ts";
import { BUBBLES_INTERPRET_BAY } from "../domain/plantBays.ts";
import type { FactoryEvent, FactoryEventAttrs } from "../types/index.ts";

type FlipbookAttrs = FactoryEventAttrs & { bubble_items?: unknown };

export interface FlipbookEntry {
  fieldId: string;
  sheetId: string | null;
  detectSeq: number;
  interpretSeq: number | null;
  detectAttrs: FlipbookAttrs;
  interpretAttrs: FlipbookAttrs;
}

export interface FieldFlipbook {
  sheetId: string | null;
  entries: FlipbookEntry[];
  /** Current page; `entries.length` is the closing global page. */
  index: number;
  globalSeq: number | null;
  pageCount: number;
  sheetDimensions: unknown;
}

export interface FlipbookPaintDeps {
  book: FieldFlipbook | null;
  cursor: number;
  layersForBay: (eventsUpTo: readonly FactoryEvent[], bayId: string) => ActivityLayer[];
  meanBarBinSize: number;
}

interface BubbleItem {
  mean?: unknown;
  name?: string | null;
  bubble?: string | null;
}

export function buildFieldFlipbook(
  events: readonly FactoryEvent[],
  cursorSeq: number,
): FieldFlipbook | null {
  // One sheet's detect order = flipbook pages; interpret supplies local_threshold.
  let sheetId: string | null = null;
  for (const event of events) {
    if (event.status !== "finished") continue;
    if (event.kind !== "omr.file.detection.bubbles_threshold") continue;
    if ((event.seq || 0) > cursorSeq) break;
    if (event.sheet_id) sheetId = event.sheet_id;
  }
  if (!sheetId) {
    for (const event of events) {
      if (
        event.status === "finished" &&
        event.kind === "omr.file.detection.bubbles_threshold" &&
        event.sheet_id
      ) {
        sheetId = event.sheet_id;
        break;
      }
    }
  }
  const detectByField = new Map<string, FactoryEvent>();
  const interpretByField = new Map<string, FactoryEvent>();
  let globalSeq: number | null = null;
  let sheetDimensions: unknown = null;
  for (const event of events) {
    if (event.status !== "finished") continue;
    if (sheetId && event.sheet_id && event.sheet_id !== sheetId) continue;
    const kind = event.kind || "";
    if (kind === "omr.file.interpretation.bubbles_threshold.threshold_calculation") {
      globalSeq = event.seq || 0;
      sheetDimensions = event.attrs?.sheet_dimensions_px ?? null;
      continue;
    }
    if (!event.field_id) continue;
    if (kind === "omr.file.detection.bubbles_threshold") {
      if (!detectByField.has(event.field_id)) detectByField.set(event.field_id, event);
    } else if (kind === "omr.file.interpretation.bubbles_threshold") {
      interpretByField.set(event.field_id, event);
    }
  }
  const entries: FlipbookEntry[] = [];
  for (const [fieldId, detectEv] of detectByField.entries()) {
    const interpretEv = interpretByField.get(fieldId);
    entries.push({
      fieldId,
      sheetId: detectEv.sheet_id || sheetId,
      detectSeq: detectEv.seq || 0,
      interpretSeq: interpretEv ? interpretEv.seq || 0 : null,
      detectAttrs: detectEv.attrs || {},
      interpretAttrs: interpretEv?.attrs || {},
    });
  }
  if (!entries.length) return null;
  const pageCount = entries.length + 1; // final page = sheet global plot
  let index = 0;
  for (let i = 0; i < entries.length; i += 1) {
    const jumpSeq = entries[i]!.interpretSeq || entries[i]!.detectSeq;
    if (jumpSeq <= cursorSeq) index = i;
  }
  if (globalSeq != null && globalSeq <= cursorSeq && index === entries.length - 1) {
    // Past reduce with all fields seen → land on the closing global page.
    const lastFieldSeq = flipbookJumpSeq(entries[entries.length - 1]!);
    if (cursorSeq >= Math.max(globalSeq, lastFieldSeq)) index = entries.length;
  }
  return { sheetId, entries, index, globalSeq, pageCount, sheetDimensions };
}

export function flipbookJumpSeq(
  entry: Pick<FlipbookEntry, "detectSeq" | "interpretSeq">,
): number {
  // Prefer interpret seq so local_threshold_for_field is in-range when it exists.
  if (entry.interpretSeq != null) return entry.interpretSeq;
  return entry.detectSeq;
}

export function flipbookPageCount(book: FieldFlipbook | null | undefined): number {
  if (!book?.entries.length) return 0;
  return book.pageCount || book.entries.length + 1;
}

export function flipbookOnGlobalPage(book: FieldFlipbook | null | undefined): boolean {
  return Boolean(book?.entries.length && book.index >= book.entries.length);
}

export function flipbookHintText(book: FieldFlipbook | null | undefined): string {
  if (!book?.entries.length) return "";
  const pages = flipbookPageCount(book);
  if (flipbookOnGlobalPage(book)) {
    return `Field flipbook ${pages}/${pages} · sheet · global threshold`;
  }
  const entry = book.entries[book.index]!;
  return (
    `Field flipbook ${book.index + 1}/${pages}` +
    ` · ${entry.fieldId}` +
    (typeof entry.interpretAttrs.local_threshold_for_field === "number"
      ? ` · local=${entry.interpretAttrs.local_threshold_for_field}`
      : " · means only")
  );
}

function paintGlobalFlipbookPage(
  ctx: CanvasRenderingContext2D,
  panel: ThresholdPanel,
  plot: PlotRect,
  eventsUpTo: readonly FactoryEvent[],
  deps: FlipbookPaintDeps,
): boolean {
  const { book, layersForBay, meanBarBinSize } = deps;
  // Closing page: same series as plot_global_threshold (sheet means + thr/thr2).
  // Mean-intensity strategy lives on the interpret bay.
  const layers = layersForBay(eventsUpTo, BUBBLES_INTERPRET_BAY);
  const layer =
    layers.find((item) => item.strategyId === "bubbles_threshold") ||
    layers.find((item) => item.normalizeMode === "mean_0_255") ||
    layers[0];
  const pages = flipbookPageCount(book);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 13px sans-serif";
  if (!layer?.signals.length) {
    ctx.fillText(
      `sheet · global · ${pages}/${pages} · waiting for threshold…`,
      plot.left,
      plot.top + 2,
    );
    return true;
  }
  const thr = [...layer.cuts].reverse().find((cut) => cut.label === "thr");
  const thr2 = [...layer.cuts].reverse().find((cut) => cut.label === "thr2");
  const sheetConf = layerSheetConfidence(layer);
  const titleBits = [
    "Mean Intensity Barplot · sheet",
    `${pages}/${pages}`,
    `n=${layer.signals.length}`,
    thr ? `thr=${Number(thr.value).toFixed(0)}` : null,
    thr2 ? `thr2=${Number(thr2.value).toFixed(0)}` : null,
    sheetConf != null ? `sheet=${sheetConf.toFixed(2)}` : null,
  ].filter(Boolean);
  ctx.fillText(titleBits.join(" · "), plot.left, plot.top + 2);
  const barPlot = {
    left: plot.left,
    right: plot.right,
    top: plot.top + 18,
    bottom: plot.bottom - 8,
  };
  const binSize = meanBarBinSize;
  const bars = binSortedSignals(layer.signals, binSize);
  const { yMin, yMax } = yRangeForBars(bars, [thr?.value, thr2?.value]);
  paintBarsInPlot(ctx, bars, barPlot, layer.color || "#38bdf8", {
    labelBars: bars.length <= 40,
    yMin,
    yMax,
  });
  if (thr) {
    const thrKey = `global:${thr.seq}:${Number(thr.value).toFixed(2)}`;
    panel.thrSwipeKey = thrKey;
    const thrY = valueAxisY(barPlot, yMin, yMax, thr.value);
    const thrAge = panel.anim.progress("globalThreshold", thrKey);
    if (thrAge < 1) {
      paintThresholdSword(
        ctx,
        barPlot,
        thrY,
        thrAge,
        "rgba(34, 197, 94, 0.98)",
        `thr=${thr.value.toFixed(0)}`,
        barPlot.left + 4,
      );
    } else {
      paintValueAxisLine(
        ctx,
        barPlot,
        yMin,
        yMax,
        thr.value,
        "rgba(34, 197, 94, 0.95)",
        "dashed",
        `thr=${thr.value.toFixed(0)}`,
        barPlot.left + 4,
      );
    }
    if (thr2) {
      const thr2Y = valueAxisY(barPlot, yMin, yMax, thr2.value);
      const thr2Age = panel.anim.progress("secondThreshold", thrKey);
      if (thr2Age < 1 && thr2Age > 0) {
        paintThresholdSword(
          ctx,
          barPlot,
          thr2Y,
          thr2Age,
          "rgba(248, 113, 113, 0.98)",
          `thr2=${thr2.value.toFixed(0)}`,
          barPlot.left + 78,
        );
      } else if (thr2Age >= 1) {
        paintValueAxisLine(
          ctx,
          barPlot,
          yMin,
          yMax,
          thr2.value,
          "rgba(248, 113, 113, 0.95)",
          "dotted",
          `thr2=${thr2.value.toFixed(0)}`,
          barPlot.left + 78,
        );
      }
    }
  }
  return true;
}

export function paintFieldFlipbookPage(
  ctx: CanvasRenderingContext2D,
  panel: ThresholdPanel,
  plot: PlotRect,
  eventsUpTo: readonly FactoryEvent[],
  deps: FlipbookPaintDeps,
): boolean {
  const { book, cursor } = deps;
  if (!book?.entries.length) return false;
  if (flipbookOnGlobalPage(book)) {
    return paintGlobalFlipbookPage(ctx, panel, plot, eventsUpTo, deps);
  }
  const entry = book.entries[book.index]!;
  const detectAttrs = entry.detectAttrs || {};
  const interpretAttrs = entry.interpretAttrs || {};
  const items: BubbleItem[] =
    Array.isArray(detectAttrs.bubble_items) && detectAttrs.bubble_items.length
      ? (detectAttrs.bubble_items as BubbleItem[])
      : Array.isArray(detectAttrs.bubble_means)
        ? detectAttrs.bubble_means.map((mean: unknown, i) => ({
            mean,
            name: String(i),
            field: entry.fieldId,
          }))
        : [];
  if (!items.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "13px sans-serif";
    ctx.fillText(`waiting for ${entry.fieldId} means…`, plot.left, plot.top + 24);
    return true;
  }
  const signals = items
    .map((row) => ({
      value: Number(row.mean),
      name: row.name || row.bubble || null,
      label: entry.fieldId,
    }))
    .filter((s) => Number.isFinite(s.value))
    .sort((a, b) => a.value - b.value);
  const interpretReady = entry.interpretSeq != null && entry.interpretSeq <= cursor;
  const localThr =
    interpretReady && typeof interpretAttrs.local_threshold_for_field === "number"
      ? interpretAttrs.local_threshold_for_field
      : null;
  const fileThr =
    interpretReady && typeof interpretAttrs.file_level_fallback_threshold === "number"
      ? interpretAttrs.file_level_fallback_threshold
      : null;
  const splitMean =
    typeof detectAttrs.confidence_split_mean === "number"
      ? detectAttrs.confidence_split_mean
      : null;
  const maxJump =
    typeof detectAttrs.confidence_max_jump === "number"
      ? detectAttrs.confidence_max_jump
      : null;
  const conf =
    typeof detectAttrs.confidence === "number" ? detectAttrs.confidence : null;
  const pages = flipbookPageCount(book);
  const titleBits = [
    `Field means · ${entry.fieldId}`,
    `${book.index + 1}/${pages}`,
    conf != null ? `c=${conf.toFixed(2)}` : null,
    localThr != null
      ? `local=${localThr.toFixed(1)}`
      : maxJump != null
        ? `detect · gap=${maxJump.toFixed(1)}`
        : "detect (no local yet)",
  ].filter(Boolean);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 13px sans-serif";
  ctx.fillText(titleBits.join(" · "), plot.left, plot.top + 2);
  const barPlot = {
    left: plot.left,
    right: plot.right,
    top: plot.top + 18,
    bottom: plot.bottom - 8,
  };
  const extras = [localThr, fileThr, splitMean].filter(
    (v): v is number => typeof v === "number",
  );
  const { yMin, yMax } = yRangeForBars(signals, extras);
  paintBarsInPlot(ctx, signals, barPlot, "#38bdf8", {
    labelBars: signals.length <= 16,
    yMin,
    yMax,
  });
  const gapInfo = largestMeanGap(signals);
  if (localThr == null && gapInfo) {
    paintVerticalGapLine(ctx, barPlot, signals, gapInfo, maxJump ?? gapInfo.gap);
  }
  if (localThr != null) {
    const age = panel.anim.progress(
      "flipbookLocalThreshold",
      `local:${entry.fieldId}:${localThr}`,
    );
    const y = valueAxisY(barPlot, yMin, yMax, localThr);
    if (age < 1) {
      paintThresholdSword(
        ctx,
        barPlot,
        y,
        age,
        "rgba(34, 197, 94, 0.98)",
        `local=${localThr.toFixed(0)}`,
        barPlot.left + 4,
      );
    } else {
      paintValueAxisLine(
        ctx,
        barPlot,
        yMin,
        yMax,
        localThr,
        "rgba(34, 197, 94, 0.95)",
        "dashed",
        `local=${localThr.toFixed(0)}`,
        barPlot.left + 4,
      );
    }
  } else if (splitMean != null) {
    paintValueAxisLine(
      ctx,
      barPlot,
      yMin,
      yMax,
      splitMean,
      "rgba(250, 204, 21, 0.8)",
      "dashed",
      `split=${splitMean.toFixed(0)}`,
      barPlot.left + 4,
    );
  }
  if (fileThr != null) {
    paintValueAxisLine(
      ctx,
      barPlot,
      yMin,
      yMax,
      fileThr,
      "rgba(148, 163, 184, 0.75)",
      "dotted",
      `fallback=${fileThr.toFixed(0)}`,
      barPlot.left + 90,
    );
  }
  return true;
}
